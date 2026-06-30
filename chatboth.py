

import os
import sqlite3
import threading
import datetime
import tkinter as tk
from tkinter import ttk, messagebox, filedialog
from typing import Optional

try:
    import openai
except ImportError:
    openai = None  # handled at runtime with a friendly error message

try:
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import cm
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
    from reportlab.lib import colors as rl_colors
    REPORTLAB_OK = True
except ImportError:
    REPORTLAB_OK = False

try:
    import pyperclip
    PYPERCLIP_OK = True
except ImportError:
    PYPERCLIP_OK = False


THEMES: dict[str, dict] = {
    "dark": {
        "bg":             "#0b1120",
        "sidebar":        "#111827",
        "surface":        "#1f2937",
        "user_bubble":    "#14b8a6",
        "ai_bubble":      "#1f2937",
        "user_fg":        "#06251f",
        "ai_fg":          "#e5e7eb",
        "input_bg":       "#1f2937",
        "input_fg":       "#f9fafb",
        "button_bg":      "#14b8a6",
        "button_fg":      "#06251f",
        "button_hover":   "#2dd4bf",
        "timestamp_fg":   "#6b7280",
        "search_hl":      "#fb7185",
        "scrollbar":      "#374151",
        "label_fg":       "#9ca3af",
        "title_fg":       "#5eead4",
        "typing_fg":      "#9ca3af",
        "border":         "#374151",
        "accent":         "#f472b6",
        "online_dot":     "#34d399",
        "gradient_start": "#0f766e",
        "gradient_end":   "#0b1120",
    },
    "light": {
        "bg":             "#f8fafc",
        "sidebar":        "#ffffff",
        "surface":        "#eef2f7",
        "user_bubble":    "#0d9488",
        "ai_bubble":      "#eef2f7",
        "user_fg":        "#ffffff",
        "ai_fg":          "#1e293b",
        "input_bg":       "#ffffff",
        "input_fg":       "#1e293b",
        "button_bg":      "#0d9488",
        "button_fg":      "#ffffff",
        "button_hover":   "#0f766e",
        "timestamp_fg":   "#94a3b8",
        "search_hl":      "#e11d48",
        "scrollbar":      "#cbd5e1",
        "label_fg":       "#475569",
        "title_fg":       "#0d9488",
        "typing_fg":      "#64748b",
        "border":         "#e2e8f0",
        "accent":         "#fb7185",
        "online_dot":     "#22c55e",
        "gradient_start": "#2dd4bf",
        "gradient_end":   "#f8fafc",
    },
}


def _hex_to_rgb(hexcolor: str) -> tuple[int, int, int]:
    hexcolor = hexcolor.lstrip("#")
    return tuple(int(hexcolor[i:i + 2], 16) for i in (0, 2, 4))  # type: ignore


def _rgb_to_hex(rgb: tuple[int, int, int]) -> str:
    return "#%02x%02x%02x" % rgb


def _lerp_color(c1: str, c2: str, t: float) -> str:
    r1, g1, b1 = _hex_to_rgb(c1)
    r2, g2, b2 = _hex_to_rgb(c2)
    r = int(r1 + (r2 - r1) * t)
    g = int(g1 + (g2 - g1) * t)
    b = int(b1 + (b2 - b1) * t)
    return _rgb_to_hex((r, g, b))


def _rounded_rect_points(x1: float, y1: float, x2: float, y2: float, radius: float) -> list[float]:
    """Flat coordinate list for a smooth rounded rectangle polygon."""
    r = radius
    return [
        x1 + r, y1,
        x2 - r, y1,
        x2,     y1,
        x2,     y1 + r,
        x2,     y2 - r,
        x2,     y2,
        x2 - r, y2,
        x1 + r, y2,
        x1,     y2,
        x1,     y2 - r,
        x1,     y1 + r,
        x1,     y1,
    ]


class Database:
    """Handles all SQLite persistence for chat messages."""

    DB_PATH = "novachat_history.db"

    def __init__(self) -> None:
        try:
            self._conn = sqlite3.connect(self.DB_PATH, check_same_thread=False)
            self._conn.row_factory = sqlite3.Row
            self._lock = threading.Lock()
            self._create_schema()
        except sqlite3.Error as exc:
            raise RuntimeError(f"Database init failed: {exc}") from exc

    def _create_schema(self) -> None:
        ddl = """
        CREATE TABLE IF NOT EXISTS messages (
            id         INTEGER PRIMARY KEY AUTOINCREMENT,
            role       TEXT    NOT NULL CHECK(role IN ('user', 'assistant')),
            content    TEXT    NOT NULL,
            timestamp  TEXT    NOT NULL
        );
        """
        with self._lock:
            self._conn.execute(ddl)
            self._conn.commit()

    def save_message(self, role: str, content: str) -> str:
        ts = datetime.datetime.now().isoformat(sep=" ", timespec="seconds")
        sql = "INSERT INTO messages (role, content, timestamp) VALUES (?, ?, ?)"
        try:
            with self._lock:
                self._conn.execute(sql, (role, content, ts))
                self._conn.commit()
        except sqlite3.Error as exc:
            raise RuntimeError(f"Failed to save message: {exc}") from exc
        return ts

    def load_all_messages(self) -> list[sqlite3.Row]:
        sql = "SELECT role, content, timestamp FROM messages ORDER BY id"
        with self._lock:
            return self._conn.execute(sql).fetchall()

    def search_messages(self, query: str) -> list[sqlite3.Row]:
        sql = (
            "SELECT role, content, timestamp FROM messages "
            "WHERE content LIKE ? ORDER BY id"
        )
        with self._lock:
            return self._conn.execute(sql, (f"%{query}%",)).fetchall()

    def clear_history(self) -> None:
        with self._lock:
            self._conn.execute("DELETE FROM messages")
            self._conn.commit()

    def close(self) -> None:
        self._conn.close()


# ─────────────────────────────────────────────────────────────────────────────
# OpenAI client wrapper (unchanged behaviour, "Nova" persona prompt)
# ─────────────────────────────────────────────────────────────────────────────
class AIClient:
    """Thin wrapper around the OpenAI chat-completions API."""

    MODEL = "gpt-4o-mini"
    SYSTEM_PROMPT = (
        "You are Nova, a friendly and insightful AI companion. "
        "Provide accurate, concise answers and ask clarifying questions when needed."
    )
    TIMEOUT = 30  # seconds

    def __init__(self) -> None:
        if openai is None:
            raise RuntimeError(
                "openai package is not installed.\n"
                "Run:  pip install openai"
            )
        api_key = os.environ.get("OPENAI_API_KEY", "").strip()
        if not api_key:
            raise RuntimeError(
                "OPENAI_API_KEY environment variable is not set.\n"
                "Set it before launching the app."
            )
        self._client = openai.OpenAI(api_key=api_key, timeout=self.TIMEOUT)

    def stream_response(
        self,
        history: list[dict],
        on_token: callable,
        on_done: callable,
        on_error: callable,
    ) -> None:
        messages = [{"role": "system", "content": self.SYSTEM_PROMPT}] + history
        full_text = ""
        try:
            with self._client.chat.completions.create(
                model=self.MODEL,
                messages=messages,
                stream=True,
            ) as stream:
                for chunk in stream:
                    delta = chunk.choices[0].delta.content
                    if delta:
                        full_text += delta
                        on_token(delta)
            on_done(full_text)
        except openai.APIConnectionError:
            on_error("No internet connection. Please check your network.")
        except openai.AuthenticationError:
            on_error("Invalid API key. Check your OPENAI_API_KEY.")
        except openai.RateLimitError:
            on_error("Rate limit exceeded. Please wait a moment and try again.")
        except openai.APITimeoutError:
            on_error(f"Request timed out after {self.TIMEOUT}s. Try again.")
        except openai.APIStatusError as exc:
            on_error(f"API error {exc.status_code}: {exc.message}")
        except Exception as exc:  # noqa: BLE001
            on_error(f"Unexpected error: {exc}")


# ─────────────────────────────────────────────────────────────────────────────
# PDF exporter (re-themed to the Aurora teal/coral palette)
# ─────────────────────────────────────────────────────────────────────────────
class PDFExporter:
    """Export a list of messages to a formatted PDF using ReportLab."""

    @staticmethod
    def export(messages: list[dict], filepath: str) -> None:
        if not REPORTLAB_OK:
            raise RuntimeError(
                "reportlab is not installed.\n"
                "Run:  pip install reportlab"
            )

        doc = SimpleDocTemplate(
            filepath,
            pagesize=A4,
            leftMargin=2 * cm,
            rightMargin=2 * cm,
            topMargin=2 * cm,
            bottomMargin=2 * cm,
        )
        styles = getSampleStyleSheet()

        title_style = ParagraphStyle(
            "ChatTitle",
            parent=styles["Heading1"],
            textColor=rl_colors.HexColor("#0d9488"),
            fontSize=18,
            spaceAfter=12,
        )
        user_style = ParagraphStyle(
            "ChatUser",
            parent=styles["Normal"],
            textColor=rl_colors.HexColor("#ffffff"),
            backColor=rl_colors.HexColor("#0d9488"),
            leftIndent=40,
            fontSize=11,
            spaceAfter=4,
            borderPadding=(4, 6, 4, 6),
        )
        ai_style = ParagraphStyle(
            "ChatAI",
            parent=styles["Normal"],
            textColor=rl_colors.HexColor("#1e293b"),
            backColor=rl_colors.HexColor("#eef2f7"),
            rightIndent=40,
            fontSize=11,
            spaceAfter=4,
            borderPadding=(4, 6, 4, 6),
        )
        ts_style = ParagraphStyle(
            "ChatTS",
            parent=styles["Normal"],
            textColor=rl_colors.HexColor("#94a3b8"),
            fontSize=8,
            spaceAfter=8,
        )

        story = [
            Paragraph("NovaChat — Conversation Export", title_style),
            Paragraph(
                f"Exported on {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
                ts_style,
            ),
            Spacer(1, 0.5 * cm),
        ]

        for msg in messages:
            role = msg["role"]
            content = msg["content"].replace("\n", "<br/>")
            ts = msg.get("timestamp", "")
            label = "You" if role == "user" else "Nova"
            style = user_style if role == "user" else ai_style
            story.append(Paragraph(f"<b>{label}:</b> {content}", style))
            story.append(Paragraph(ts, ts_style))

        doc.build(story)



class NovaChatApp(tk.Tk):
    """
    Root Tkinter window for the NovaChat application.

    A sidebar-navigation layout with rounded, avatar-tagged chat bubbles,
    a gradient header, an animated typing indicator and a pill-shaped
    input bar — built on the same Database / AIClient / PDFExporter
    services as the original chatbot.
    """

    APP_TITLE = "NovaChat — AI Companion"
    MIN_WIDTH = 860
    MIN_HEIGHT = 620

    def __init__(self) -> None:
        super().__init__()
        self.title(self.APP_TITLE)
        self.minsize(self.MIN_WIDTH, self.MIN_HEIGHT)
        self.geometry("1000x700")

        # ── State ──────────────────────────────────────────────────────────
        self._current_theme: str = "dark"
        self._theme: dict = THEMES["dark"]
        self._conversation_history: list[dict] = []
        self._is_streaming: bool = False
        self._search_mode: bool = False
        self._bubble_widgets: list[dict] = []
        self._typing_after_id: Optional[str] = None
        self._typing_dots: int = 0
        self._input_window_id: Optional[int] = None

        # ── Services ───────────────────────────────────────────────────────
        self._db: Optional[Database] = None
        self._ai: Optional[AIClient] = None
        self._ai_init_error: str = ""
        self._init_services()

        # ── Build UI then load history ─────────────────────────────────────
        self._build_ui()
        self._apply_theme()
        self._load_history_from_db()

        self.protocol("WM_DELETE_WINDOW", self._on_close)
        self.bind_all("<Control-f>", lambda _e: self._toggle_search())

    # ──────────────────────────────────────────────────────────────────────
    # Service initialisation
    # ──────────────────────────────────────────────────────────────────────

    def _init_services(self) -> None:
        try:
            self._db = Database()
        except RuntimeError as exc:
            messagebox.showerror("Database Error", str(exc))
            self._db = None

        try:
            self._ai = AIClient()
        except RuntimeError as exc:
            self._ai_init_error = str(exc)
            self._ai = None

    # ──────────────────────────────────────────────────────────────────────
    # UI construction
    # ──────────────────────────────────────────────────────────────────────

    def _build_ui(self) -> None:
        self.columnconfigure(0, weight=0)
        self.columnconfigure(1, weight=1)
        self.rowconfigure(1, weight=1)

        self._build_sidebar()
        self._build_header()
        self._build_chat_area()
        self._build_search_bar()
        self._build_input_area()

    # ── Sidebar ──────────────────────────────────────────────────────────
    def _build_sidebar(self) -> None:
        self._sidebar = tk.Frame(self, width=232)
        self._sidebar.grid(row=0, column=0, rowspan=4, sticky="ns")
        self._sidebar.grid_propagate(False)

        self._logo_frame = tk.Frame(self._sidebar)
        self._logo_frame.pack(fill="x", pady=(26, 6), padx=20)
        self._logo_label = tk.Label(self._logo_frame, text="💫", font=("Segoe UI", 24))
        self._logo_label.pack(side="left")
        self._title_box = tk.Frame(self._logo_frame)
        self._title_box.pack(side="left", padx=(10, 0))
        self._title_label = tk.Label(self._title_box, text="NovaChat", font=("Segoe UI", 15, "bold"))
        self._title_label.pack(anchor="w")
        self._subtitle_label = tk.Label(self._title_box, text="AI Companion", font=("Segoe UI", 8))
        self._subtitle_label.pack(anchor="w")

        self._sep = tk.Frame(self._sidebar, height=1)
        self._sep.pack(fill="x", padx=18, pady=(16, 14))

        nav_specs = [
            ("🔍", "Search  (Ctrl+F)", self._toggle_search),
            ("💾", "Save as TXT", self._save_as_txt),
            ("📄", "Export PDF", self._export_pdf),
            ("🧹", "Clear Chat", self._clear_chat),
        ]
        self._nav_buttons: list[tk.Button] = []
        for icon, label, cmd in nav_specs:
            btn = tk.Button(
                self._sidebar,
                text=f"   {icon}   {label}",
                anchor="w",
                font=("Segoe UI", 10),
                relief="flat",
                bd=0,
                cursor="hand2",
                command=cmd,
                padx=4,
                pady=11,
            )
            btn.pack(fill="x", padx=12, pady=2)
            self._nav_buttons.append(btn)
            self._add_nav_hover(btn)

        self._sidebar_spacer = tk.Frame(self._sidebar)
        self._sidebar_spacer.pack(fill="both", expand=True)

        self._theme_btn = tk.Button(
            self._sidebar,
            text="   🌙   Switch Theme",
            anchor="w",
            font=("Segoe UI", 10),
            relief="flat",
            bd=0,
            cursor="hand2",
            command=self._toggle_theme,
            padx=4,
            pady=11,
        )
        self._theme_btn.pack(fill="x", padx=12, pady=(2, 6))
        self._add_nav_hover(self._theme_btn)

        self._footer_label = tk.Label(self._sidebar, text="Powered by GPT-4o-mini", font=("Segoe UI", 8))
        self._footer_label.pack(pady=(0, 18))

    def _add_nav_hover(self, btn: tk.Button) -> None:
        btn.bind("<Enter>", lambda _e, b=btn: b.configure(bg=self._theme["surface"]))
        btn.bind("<Leave>", lambda _e, b=btn: b.configure(bg=self._theme["sidebar"]))

    # ── Gradient header ──────────────────────────────────────────────────
    def _build_header(self) -> None:
        self._header_canvas = tk.Canvas(self, height=66, highlightthickness=0, bd=0)
        self._header_canvas.grid(row=0, column=1, sticky="ew")
        self._header_canvas.bind("<Configure>", self._redraw_header)

    def _redraw_header(self, _event=None) -> None:
        t = self._theme
        w = self._header_canvas.winfo_width()
        h = self._header_canvas.winfo_height()
        if w < 2 or h < 2:
            return
        self._header_canvas.delete("all")
        step = 6
        c1, c2 = t["gradient_start"], t["gradient_end"]
        for x in range(0, w, step):
            color = _lerp_color(c1, c2, min(x / max(w - 1, 1), 1.0))
            self._header_canvas.create_rectangle(x, 0, x + step, h, fill=color, outline=color)
        self._header_canvas.create_text(
            22, h // 2 - 9, anchor="w", text="Chat with Nova",
            font=("Segoe UI", 15, "bold"), fill="#ffffff",
        )
        self._header_canvas.create_text(
            22, h // 2 + 13, anchor="w", text="Always on, always curious",
            font=("Segoe UI", 9), fill="#f0fdfa",
        )
        self._header_canvas.create_oval(w - 28, h // 2 - 5, w - 18, h // 2 + 5, fill=t["online_dot"], outline="")
        self._header_canvas.create_text(
            w - 36, h // 2, anchor="e", text="online", font=("Segoe UI", 9), fill="#f0fdfa",
        )

    # ── Scrollable chat area ────────────────────────────────────────────
    def _build_chat_area(self) -> None:
        container = tk.Frame(self)
        container.grid(row=1, column=1, sticky="nsew")
        container.columnconfigure(0, weight=1)
        container.rowconfigure(0, weight=1)
        self._chat_container = container

        self._canvas = tk.Canvas(container, highlightthickness=0, bd=0)
        self._canvas.grid(row=0, column=0, sticky="nsew")

        scrollbar = ttk.Scrollbar(container, orient="vertical", command=self._canvas.yview)
        scrollbar.grid(row=0, column=1, sticky="ns")
        self._canvas.configure(yscrollcommand=scrollbar.set)

        self._chat_frame = tk.Frame(self._canvas)
        self._chat_frame.columnconfigure(0, weight=1)
        self._canvas_window = self._canvas.create_window((0, 0), window=self._chat_frame, anchor="nw")

        self._canvas.bind("<Configure>", self._on_canvas_resize)
        self._chat_frame.bind("<Configure>", self._on_frame_configure)

        self._canvas.bind_all("<MouseWheel>", self._on_mousewheel)
        self._canvas.bind_all("<Button-4>", self._on_mousewheel)
        self._canvas.bind_all("<Button-5>", self._on_mousewheel)

    # ── Collapsible search bar ──────────────────────────────────────────
    def _build_search_bar(self) -> None:
        self._search_frame = tk.Frame(self, height=42)

        tk.Label(self._search_frame, text="🔍", font=("Segoe UI", 11)).pack(side="left", padx=(14, 6))

        self._search_var = tk.StringVar()
        self._search_entry = tk.Entry(
            self._search_frame, textvariable=self._search_var, font=("Segoe UI", 10), relief="flat",
        )
        self._search_entry.pack(side="left", fill="x", expand=True, padx=4, ipady=5)
        self._search_entry.bind("<Return>", lambda _e: self._run_search())

        tk.Button(
            self._search_frame, text="Go", command=self._run_search, relief="flat",
            padx=10, cursor="hand2", font=("Segoe UI", 9, "bold"),
        ).pack(side="left", padx=4)

        tk.Button(
            self._search_frame, text="✕", command=self._toggle_search, relief="flat",
            padx=8, cursor="hand2", font=("Segoe UI", 9),
        ).pack(side="left", padx=(0, 12))

    # ── Pill-shaped input bar ───────────────────────────────────────────
    def _build_input_area(self) -> None:
        self._input_outer = tk.Frame(self, pady=14)
        self._input_outer.grid(row=3, column=1, sticky="ew", padx=22)
        self._input_outer.columnconfigure(0, weight=1)

        self._typing_lbl = tk.Label(self._input_outer, text="", font=("Segoe UI", 9, "italic"), anchor="w")
        self._typing_lbl.grid(row=0, column=0, columnspan=2, sticky="w", pady=(0, 6))

        self._input_canvas = tk.Canvas(self._input_outer, height=46, highlightthickness=0, bd=0)
        self._input_canvas.grid(row=1, column=0, sticky="ew", padx=(0, 10))
        self._input_canvas.bind("<Configure>", self._redraw_input_pill)

        self._input_box = tk.Text(
            self._input_canvas, height=1, font=("Segoe UI", 11), relief="flat",
            wrap="word", bd=0, padx=2, pady=2, highlightthickness=0,
        )
        self._input_box.bind("<Return>", self._on_enter_key)
        self._input_box.bind("<Shift-Return>", lambda _e: None)
        self._input_box.bind("<KeyRelease>", lambda _e: self._autosize_input())

        self._send_canvas = tk.Canvas(self._input_outer, width=46, height=46, highlightthickness=0, bd=0, cursor="hand2")
        self._send_canvas.grid(row=1, column=1)
        self._send_canvas.bind("<Button-1>", lambda _e: self._on_send())
        self._send_canvas.bind("<Enter>", lambda _e: self._draw_send_button(hover=True))
        self._send_canvas.bind("<Leave>", lambda _e: self._draw_send_button(hover=False))

        self.after(60, self._autosize_input)


    def _apply_theme(self) -> None:
        t = self._theme
        self.configure(bg=t["bg"])

        # Sidebar
        self._sidebar.configure(bg=t["sidebar"])
        self._logo_frame.configure(bg=t["sidebar"])
        self._logo_label.configure(bg=t["sidebar"], fg=t["title_fg"])
        self._title_box.configure(bg=t["sidebar"])
        self._title_label.configure(bg=t["sidebar"], fg=t["title_fg"])
        self._subtitle_label.configure(bg=t["sidebar"], fg=t["label_fg"])
        self._sep.configure(bg=t["border"])
        for btn in self._nav_buttons:
            btn.configure(bg=t["sidebar"], fg=t["label_fg"],
                          activebackground=t["surface"], activeforeground=t["title_fg"])
        self._sidebar_spacer.configure(bg=t["sidebar"])
        self._theme_btn.configure(bg=t["sidebar"], fg=t["label_fg"],
                                  activebackground=t["surface"], activeforeground=t["title_fg"])
        self._footer_label.configure(bg=t["sidebar"], fg=t["label_fg"])

        # Header
        self._redraw_header()

        # Chat canvas
        self._canvas.configure(bg=t["bg"])
        self._chat_frame.configure(bg=t["bg"])

        # Search bar
        self._search_frame.configure(bg=t["surface"])
        for child in self._search_frame.winfo_children():
            try:
                child.configure(bg=t["surface"], fg=t["label_fg"], insertbackground=t["input_fg"])
            except tk.TclError:
                pass

        # Input bar
        self._input_outer.configure(bg=t["bg"])
        self._typing_lbl.configure(bg=t["bg"], fg=t["typing_fg"])
        self._input_canvas.configure(bg=t["bg"])
        self._input_box.configure(bg=t["input_bg"], fg=t["input_fg"], insertbackground=t["input_fg"])
        self._redraw_input_pill()
        self._draw_send_button()

        # Bubbles
        for bdata in self._bubble_widgets:
            self._apply_bubble_theme(bdata)

    def _toggle_theme(self) -> None:
        self._current_theme = "light" if self._current_theme == "dark" else "dark"
        self._theme = THEMES[self._current_theme]
        icon = "☀️" if self._current_theme == "light" else "🌙"
        self._theme_btn.configure(text=f"   {icon}   Switch Theme")
        self._apply_theme()



    def _on_canvas_resize(self, event: tk.Event) -> None:
        self._canvas.itemconfig(self._canvas_window, width=event.width)

    def _on_frame_configure(self, _event: tk.Event) -> None:
        self._canvas.configure(scrollregion=self._canvas.bbox("all"))

    def _on_mousewheel(self, event: tk.Event) -> None:
        if event.num == 4:
            self._canvas.yview_scroll(-1, "units")
        elif event.num == 5:
            self._canvas.yview_scroll(1, "units")
        else:
            self._canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")

    def _scroll_to_bottom(self) -> None:
        self._canvas.update_idletasks()
        self._canvas.yview_moveto(1.0)



    def _size_bubble(self, canvas: tk.Canvas, txt: tk.Text, bg_color: str, pad: int) -> None:
        """(Re)draw the rounded-rect background and fit it to the Text widget."""
        txt.update_idletasks()
        line_count = int(txt.index("end-1c").split(".")[0])
        txt.configure(height=max(1, line_count))
        txt.update_idletasks()
        w = txt.winfo_reqwidth()
        h = txt.winfo_reqheight()
        cw, ch = w + pad * 2, h + pad * 2
        canvas.configure(width=cw, height=ch)
        canvas.delete("bg")
        pts = _rounded_rect_points(1, 1, cw - 1, ch - 1, 16)
        canvas.create_polygon(pts, smooth=True, fill=bg_color, outline=bg_color, tags="bg")
        if not canvas.find_withtag("textwin"):
            canvas.create_window(pad, pad, anchor="nw", window=txt, width=w, height=h, tags="textwin")
        else:
            canvas.coords("textwin", pad, pad)
            canvas.itemconfig("textwin", width=w, height=h)

    def _add_bubble(
        self,
        role: str,
        content: str,
        timestamp: str = "",
        *,
        stream_target: Optional[dict] = None,
    ) -> dict:
        t = self._theme
        is_user = role == "user"
        bubble_bg = t["user_bubble"] if is_user else t["ai_bubble"]
        bubble_fg = t["user_fg"] if is_user else t["ai_fg"]
        anchor = "e" if is_user else "w"
        side = "right" if is_user else "left"

        outer = tk.Frame(self._chat_frame, bg=t["bg"])
        outer.pack(fill="x", padx=16, pady=(10, 0))

        row = tk.Frame(outer, bg=t["bg"])
        row.pack(anchor=anchor, side=side)

        avatar = tk.Canvas(row, width=34, height=34, bg=t["bg"], highlightthickness=0, bd=0)
        avatar_fill = t["user_bubble"] if is_user else t["accent"]
        avatar.create_oval(2, 2, 32, 32, fill=avatar_fill, outline="")
        avatar.create_text(17, 17, text=("🧑" if is_user else "🤖"), font=("Segoe UI", 13))
        if is_user:
            avatar.pack(side="right", padx=(6, 0))
        else:
            avatar.pack(side="left", padx=(0, 6))

        bubble_canvas = tk.Canvas(row, bg=t["bg"], highlightthickness=0, bd=0)
        bubble_canvas.pack(side=side)

        txt = tk.Text(
            bubble_canvas,
            bg=bubble_bg,
            fg=bubble_fg,
            font=("Segoe UI", 11),
            relief="flat",
            wrap="word",
            cursor="arrow",
            state="normal",
            width=42,
            padx=2,
            pady=2,
            highlightthickness=0,
            bd=0,
            selectbackground=t["surface"],
        )
        txt.insert("1.0", content)
        txt.configure(state="disabled")

        pad = 14
        self._size_bubble(bubble_canvas, txt, bubble_bg, pad)

        meta = tk.Frame(outer, bg=t["bg"])
        meta.pack(
            anchor=anchor, side=side, pady=(2, 0),
            padx=(46, 4) if not is_user else (4, 46),
        )
        ts_lbl = tk.Label(meta, text=timestamp, font=("Segoe UI", 8), bg=t["bg"], fg=t["timestamp_fg"])
        ts_lbl.pack(side="left")
        copy_btn = tk.Button(
            meta, text="copy", font=("Segoe UI", 8), bg=t["bg"], fg=t["label_fg"],
            relief="flat", cursor="hand2", bd=0, padx=4,
            command=lambda widget=txt: self._copy_text(widget),
        )
        copy_btn.pack(side="left", padx=(6, 0))

        bdata = {
            "role": role, "outer": outer, "row": row, "avatar": avatar,
            "bubble_canvas": bubble_canvas, "text_widget": txt,
            "ts_lbl": ts_lbl, "copy_btn": copy_btn, "pad": pad,
        }
        self._bubble_widgets.append(bdata)

        if stream_target is not None:
            stream_target["text_widget"] = txt
            stream_target["bubble_canvas"] = bubble_canvas
            stream_target["bdata"] = bdata

        self._scroll_to_bottom()
        return bdata

    def _apply_bubble_theme(self, bdata: dict) -> None:
        t = self._theme
        role = bdata["role"]
        is_user = role == "user"
        bubble_bg = t["user_bubble"] if is_user else t["ai_bubble"]
        bubble_fg = t["user_fg"] if is_user else t["ai_fg"]

        bdata["outer"].configure(bg=t["bg"])
        bdata["row"].configure(bg=t["bg"])

        avatar: tk.Canvas = bdata["avatar"]
        avatar.configure(bg=t["bg"])
        avatar.delete("all")
        avatar_fill = t["user_bubble"] if is_user else t["accent"]
        avatar.create_oval(2, 2, 32, 32, fill=avatar_fill, outline="")
        avatar.create_text(17, 17, text=("🧑" if is_user else "🤖"), font=("Segoe UI", 13))

        bdata["bubble_canvas"].configure(bg=t["bg"])
        bdata["text_widget"].configure(bg=bubble_bg, fg=bubble_fg, selectbackground=t["surface"])
        self._size_bubble(bdata["bubble_canvas"], bdata["text_widget"], bubble_bg, bdata["pad"])

        bdata["ts_lbl"].configure(bg=t["bg"], fg=t["timestamp_fg"])
        bdata["copy_btn"].configure(bg=t["bg"], fg=t["label_fg"])



    def _show_typing(self) -> None:
        self._typing_dots = 0
        self._animate_typing()

    def _animate_typing(self) -> None:
        dots = "." * (self._typing_dots % 4)
        self._typing_lbl.configure(text=f"🤖  Nova is typing{dots}")
        self._typing_dots += 1
        self._typing_after_id = self.after(400, self._animate_typing)

    def _hide_typing(self) -> None:
        if self._typing_after_id is not None:
            self.after_cancel(self._typing_after_id)
            self._typing_after_id = None
        self._typing_lbl.configure(text="")


    def _redraw_input_pill(self, _event=None) -> None:
        t = self._theme
        w = self._input_canvas.winfo_width()
        h = self._input_canvas.winfo_height()
        if w < 2 or h < 2:
            return
        self._input_canvas.delete("bg")
        radius = max(10, min(h // 2, 22))
        pts = _rounded_rect_points(1, 1, w - 1, h - 1, radius)
        self._input_canvas.create_polygon(
            pts, smooth=True, fill=t["input_bg"], outline=t["border"], width=1, tags="bg",
        )
        self._input_box.update_idletasks()
        box_h = self._input_box.winfo_reqheight()
        pad_x = 14
        pad_y = max((h - box_h) // 2, 6)
        if self._input_window_id is None:
            self._input_window_id = self._input_canvas.create_window(
                pad_x, pad_y, anchor="nw", window=self._input_box, width=w - pad_x * 2,
            )
        else:
            self._input_canvas.coords(self._input_window_id, pad_x, pad_y)
            self._input_canvas.itemconfig(self._input_window_id, width=w - pad_x * 2)

    def _autosize_input(self) -> None:
        self._input_box.update_idletasks()
        line_count = int(self._input_box.index("end-1c").split(".")[0])
        line_count = max(1, min(line_count, 6))
        self._input_box.configure(height=line_count)
        self._input_box.update_idletasks()
        req_h = self._input_box.winfo_reqheight() + 20
        self._input_canvas.configure(height=max(46, req_h))
        self._redraw_input_pill()

    def _draw_send_button(self, hover: bool = False) -> None:
        t = self._theme
        self._send_canvas.delete("all")
        if self._is_streaming:
            fill = t["border"]
        elif hover:
            fill = t["button_hover"]
        else:
            fill = t["button_bg"]
        self._send_canvas.create_oval(2, 2, 44, 44, fill=fill, outline="")
        self._send_canvas.create_text(23, 23, text="➤", font=("Segoe UI", 16, "bold"), fill=t["button_fg"])


    def _on_enter_key(self, event: tk.Event) -> str:
        if not (event.state & 0x1):
            self._on_send()
            return "break"
        return ""

    def _on_send(self) -> None:
        if self._is_streaming:
            return

        user_text = self._input_box.get("1.0", "end").strip()
        if not user_text:
            return

        if self._ai is None:
            messagebox.showerror("Configuration Error", self._ai_init_error)
            return

        self._input_box.delete("1.0", "end")
        self._autosize_input()

        ts = self._db.save_message("user", user_text) if self._db else ""
        self._add_bubble("user", user_text, ts)
        self._conversation_history.append({"role": "user", "content": user_text})

        self._is_streaming = True
        self._show_typing()
        self._draw_send_button()

        stream_ref: dict = {}
        ts_ai = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        self._add_bubble("assistant", "", ts_ai, stream_target=stream_ref)

        threading.Thread(
            target=self._ai.stream_response,
            args=(
                self._conversation_history,
                lambda token: self.after(0, self._on_token, stream_ref, token),
                lambda full: self.after(0, self._on_done, stream_ref, full),
                lambda err: self.after(0, self._on_error, stream_ref, err),
            ),
            daemon=True,
        ).start()

    def _on_token(self, stream_ref: dict, token: str) -> None:
        if "text_widget" not in stream_ref:
            return
        txt = stream_ref["text_widget"]
        canvas = stream_ref["bubble_canvas"]
        bdata = stream_ref["bdata"]
        t = self._theme
        txt.configure(state="normal")
        txt.insert("end", token)
        txt.configure(state="disabled")
        self._size_bubble(canvas, txt, t["ai_bubble"], bdata["pad"])
        self._scroll_to_bottom()

    def _on_done(self, stream_ref: dict, full_text: str) -> None:
        self._hide_typing()
        self._is_streaming = False
        self._draw_send_button()

        if self._db and full_text:
            self._db.save_message("assistant", full_text)

        self._conversation_history.append({"role": "assistant", "content": full_text})

    def _on_error(self, stream_ref: dict, error_msg: str) -> None:
        self._hide_typing()
        self._is_streaming = False
        self._draw_send_button()

        if "text_widget" in stream_ref:
            t = self._theme
            txt = stream_ref["text_widget"]
            canvas = stream_ref["bubble_canvas"]
            bdata = stream_ref["bdata"]
            txt.configure(state="normal")
            txt.delete("1.0", "end")
            txt.insert("1.0", f"⚠️  {error_msg}")
            txt.configure(state="disabled", fg=t["search_hl"])
            self._size_bubble(canvas, txt, t["ai_bubble"], bdata["pad"])


    def _load_history_from_db(self) -> None:
        if self._db is None:
            return
        try:
            rows = self._db.load_all_messages()
        except RuntimeError as exc:
            messagebox.showerror("Database Error", str(exc))
            return

        for row in rows:
            self._add_bubble(row["role"], row["content"], row["timestamp"])
            self._conversation_history.append({"role": row["role"], "content": row["content"]})



    def _toggle_search(self) -> None:
        if self._search_mode:
            self._search_frame.grid_remove()
            self._search_mode = False
            self._clear_search_highlight()
        else:
            self._search_frame.grid(row=2, column=1, sticky="ew")
            self._search_mode = True
            self._search_entry.focus_set()

    def _run_search(self) -> None:
        self._clear_search_highlight()
        query = self._search_var.get().strip()
        if not query or self._db is None:
            return

        try:
            results = self._db.search_messages(query)
        except RuntimeError as exc:
            messagebox.showerror("Search Error", str(exc))
            return

        matched_contents = {row["content"] for row in results}
        hl_color = self._theme["search_hl"]

        for bdata in self._bubble_widgets:
            txt: tk.Text = bdata["text_widget"]
            content = txt.get("1.0", "end").strip()
            if content in matched_contents:
                txt.configure(state="normal")
                txt.tag_remove("hl", "1.0", "end")
                start = "1.0"
                while True:
                    pos = txt.search(query, start, stopindex="end", nocase=True)
                    if not pos:
                        break
                    end_pos = f"{pos}+{len(query)}c"
                    txt.tag_add("hl", pos, end_pos)
                    start = end_pos
                txt.tag_configure("hl", background=hl_color, foreground="#ffffff")
                txt.configure(state="disabled")

        if not matched_contents:
            messagebox.showinfo("Search", f"No messages found for: '{query}'")

    def _clear_search_highlight(self) -> None:
        for bdata in self._bubble_widgets:
            txt: tk.Text = bdata["text_widget"]
            txt.configure(state="normal")
            txt.tag_remove("hl", "1.0", "end")
            txt.configure(state="disabled")


    def _copy_text(self, txt: tk.Text) -> None:
        content = txt.get("1.0", "end").strip()
        if PYPERCLIP_OK:
            pyperclip.copy(content)
        else:
            self.clipboard_clear()
            self.clipboard_append(content)
        messagebox.showinfo("Copied", "Message copied to clipboard.", parent=self)

    def _save_as_txt(self) -> None:
        if not self._bubble_widgets:
            messagebox.showinfo("Nothing to save", "The chat is empty.")
            return

        filepath = filedialog.asksaveasfilename(
            defaultextension=".txt",
            filetypes=[("Text files", "*.txt"), ("All files", "*.*")],
            title="Save chat as TXT",
        )
        if not filepath:
            return

        lines: list[str] = []
        for bdata in self._bubble_widgets:
            role = bdata["role"].capitalize()
            content = bdata["text_widget"].get("1.0", "end").strip()
            ts = bdata["ts_lbl"].cget("text")
            lines.append(f"[{ts}] {role}: {content}\n")

        try:
            with open(filepath, "w", encoding="utf-8") as fh:
                fh.writelines(lines)
            messagebox.showinfo("Saved", f"Chat saved to:\n{filepath}")
        except OSError as exc:
            messagebox.showerror("Save Error", str(exc))

    def _export_pdf(self) -> None:
        if not self._bubble_widgets:
            messagebox.showinfo("Nothing to export", "The chat is empty.")
            return
        if not REPORTLAB_OK:
            messagebox.showerror(
                "Missing dependency",
                "reportlab is not installed.\nRun:  pip install reportlab",
            )
            return

        filepath = filedialog.asksaveasfilename(
            defaultextension=".pdf",
            filetypes=[("PDF files", "*.pdf"), ("All files", "*.*")],
            title="Export chat as PDF",
        )
        if not filepath:
            return

        messages = [
            {
                "role": bdata["role"],
                "content": bdata["text_widget"].get("1.0", "end").strip(),
                "timestamp": bdata["ts_lbl"].cget("text"),
            }
            for bdata in self._bubble_widgets
        ]

        try:
            PDFExporter.export(messages, filepath)
            messagebox.showinfo("Exported", f"PDF saved to:\n{filepath}")
        except Exception as exc:  # noqa: BLE001
            messagebox.showerror("Export Error", str(exc))



    def _clear_chat(self) -> None:
        if not messagebox.askyesno(
            "Clear Chat",
            "This will remove all messages from the screen and the database.\n\nContinue?",
        ):
            return

        for bdata in self._bubble_widgets:
            bdata["outer"].destroy()
        self._bubble_widgets.clear()
        self._conversation_history.clear()

        if self._db:
            try:
                self._db.clear_history()
            except RuntimeError as exc:
                messagebox.showerror("Database Error", str(exc))


    def _on_close(self) -> None:
        if self._db:
            self._db.close()
        self.destroy()


def main() -> None:
    app = NovaChatApp()
    app.mainloop()


if __name__ == "__main__":
    main()