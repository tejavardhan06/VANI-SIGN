"""Local desktop sign interpreter. No web server or tunnel required."""
import os
import math
import time
import json
from pathlib import Path
import queue
import subprocess
import sys
import webbrowser
import threading
import tkinter as tk
from tkinter import ttk
import cv2
import mediapipe as mp
from PIL import Image, ImageTk
from hospital_model import hand_groups
from live_translation import LiveTranslator
from sign_language import video_index, video_sources, sentence_steps, prepare_sign_sentence, DAILY_EMERGENCY_WORDS
from sentence_nlp import rewrite_sentence, warm_model, DEFAULT_MODEL

ROOT = Path(__file__).resolve().parent
AI_REWRITE_WAIT_SECONDS = 10
for variable, folder in (("TCL_LIBRARY", "tcl8.6"), ("TK_LIBRARY", "tk8.6")):
    local_library = ROOT / ".runtime" / folder
    if local_library.is_dir():
        os.environ[variable] = str(local_library)


class App:
    def __init__(self, window):
        self.window = window
        window.title("Vani-Sign | Camera and text to sign")
        window.geometry("1180x900")
        window.minsize(980, 700)
        self.stop = threading.Event()
        self.camera_changed = threading.Event()
        self.camera_source = 0
        self.events = queue.Queue(maxsize=1)
        self.camera_metrics = {"hands": 0, "fps": 0.0, "tracking_ms": 0.0}
        self.tracking_complexity = 0
        self.mirror_camera = False
        self.speech_events = queue.Queue()
        self.download_events = queue.Queue()
        self.rewrite_events = queue.Queue()
        self.ai_status_events = queue.Queue()
        self.rewrite_busy = False
        self.pending_rewrite = None
        self.rewrite_cancel = threading.Event()
        self.rewrite_waiting = None
        self.download_process = None
        self.play_generation = 0
        self.steps = []
        self.step_position = -1
        self.translator = LiveTranslator()
        self.player = None
        self.speech_process = None
        self.index = video_index(ROOT)
        self.detected = tk.StringVar(value="Detected words: waiting for hands")
        self.status = tk.StringVar(value="Opening camera…")
        self.play_status = tk.StringVar(value="Type a word or sentence to play local sign videos.")
        self.build_interface()
        window.protocol("WM_DELETE_WINDOW", self.close)
        threading.Thread(target=self.capture, daemon=True).start()
        window.after(30, self.poll)
        window.after(80, self.animate)
        window.after(300, self.check_sentence_ai)
        self.entry.focus_set()

    def build_interface(self):
        self.colors = {"bg": "#eff2fc", "ink": "#172443", "muted": "#65738e",
                       "purple": "#7356eb", "teal": "#0b9d9b", "card": "#ffffff"}
        c = self.colors
        self.window.configure(background=c["bg"])
        style = ttk.Style(self.window)
        style.theme_use("clam")
        style.configure(".", font=("Segoe UI", 10), foreground=c["ink"])
        style.configure("TFrame", background=c["bg"])
        style.configure("TLabel", background=c["bg"], foreground=c["ink"])
        style.configure("Card.TFrame", background="white")
        style.configure("Card.TLabel", background="white")
        style.configure("Muted.TLabel", background="white", foreground=c["muted"], font=("Segoe UI", 9))
        style.configure("TButton", background="#e8e5fc", foreground="#4c3898", borderwidth=0, padding=(12, 9), font=("Segoe UI Semibold", 10))
        style.map("TButton", background=[("active", "#d8d1fa"), ("disabled", "#edf0f6")], foreground=[("disabled", "#a0a9bc")])
        style.configure("Primary.TButton", background=c["purple"], foreground="white", padding=(18, 10))
        style.map("Primary.TButton", background=[("active", "#5c40cf"), ("disabled", "#b6a9ed")])
        style.configure("Teal.TButton", background="#d4f5f0", foreground="#087b78")
        style.map("Teal.TButton", background=[("active", "#b1e9df")])
        style.configure("Danger.TButton", background="#fff0ee", foreground="#ba5260")
        style.map("Danger.TButton", background=[("active", "#ffddd8")])
        style.configure("TEntry", padding=10, fieldbackground="white", bordercolor="#dddff0", lightcolor="#dddff0", darkcolor="#dddff0")
        style.map("TEntry", bordercolor=[("focus", c["purple"])])
        style.configure("TCombobox", padding=6, fieldbackground="white", background="#ece9fa", bordercolor="#dddff0")
        style.configure("TCheckbutton", background="white", padding=(0, 4))
        style.map("TCheckbutton", background=[("active", "#f5f2ff")])
        style.configure("TNotebook", background=c["bg"], borderwidth=0)
        style.configure("TNotebook.Tab", padding=(22, 9), background="#e4e8f6", foreground=c["muted"])
        style.map("TNotebook.Tab", background=[("selected", "white")], foreground=[("selected", c["purple"])])
        style.configure("Sign.Horizontal.TProgressbar", troughcolor="#eae7fb", background=c["purple"], borderwidth=0, thickness=5)
        self.window.option_add("*TCombobox*Listbox.background", "white")
        self.window.option_add("*TCombobox*Listbox.foreground", c["ink"])

        header = tk.Frame(self.window, bg="#172443", padx=24, pady=18)
        header.pack(fill="x")
        logo = tk.Label(header, text="V", bg=c["purple"], fg="white", font=("Segoe UI Black", 26), width=2)
        logo.pack(side="left", padx=(0, 14))
        brand = tk.Frame(header, bg="#172443")
        brand.pack(side="left")
        tk.Label(brand, text="Vani-Sign", bg="#172443", fg="white", font=("Segoe UI Semibold", 23)).pack(anchor="w")
        tk.Label(brand, text="A little less distance. A little more understanding.", bg="#172443", fg="#b8c5e3", font=("Segoe UI", 10)).pack(anchor="w")
        self.motion = tk.BooleanVar(value=True)
        self.signal = tk.Canvas(header, width=112, height=48, bg="#172443", highlightthickness=0)
        self.signal.pack(side="right", padx=(18, 0))
        tk.Label(header, text=f"{len(self.index)} SIGN WORDS  /  5 CAMERA CLASSES", bg="#243654", fg="#99e9dd", font=("Segoe UI Semibold", 9), padx=13, pady=9).pack(side="right")

        tabs = ttk.Notebook(self.window)
        tabs.pack(fill="both", expand=True, padx=18, pady=(12, 14))
        workspace = ttk.Frame(tabs)
        settings = ttk.Frame(tabs, padding=18)
        tabs.add(workspace, text="  Interpreter  ")
        tabs.add(settings, text="  Camera & preferences  ")
        # Scroll the workspace on smaller displays instead of clipping controls.
        canvas = tk.Canvas(workspace, background=c["bg"], highlightthickness=0)
        scrollbar = ttk.Scrollbar(workspace, orient="vertical", command=canvas.yview)
        scrollbar.pack(side="right", fill="y")
        canvas.pack(side="left", fill="both", expand=True)
        canvas.configure(yscrollcommand=scrollbar.set)
        body = ttk.Frame(canvas, padding=(2, 10, 12, 10))
        body_id = canvas.create_window((0, 0), window=body, anchor="nw")
        body.bind("<Configure>", lambda event: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.bind("<Configure>", lambda event: canvas.itemconfigure(body_id, width=event.width))
        def wheel(event):
            if tabs.select() == str(workspace):
                canvas.yview_scroll(-int(event.delta / 120), "units")
        self.window.bind("<MouseWheel>", wheel, add="+")

        def card(parent, title, accent, subtitle=None):
            outer = tk.Frame(parent, background="white", highlightbackground="#e0e4f3", highlightthickness=1)
            tk.Frame(outer, background=accent, height=3).pack(fill="x")
            inside = ttk.Frame(outer, style="Card.TFrame", padding=(16, 11))
            inside.pack(fill="both", expand=True)
            ttk.Label(inside, text=title, style="Card.TLabel", font=("Segoe UI Semibold", 11), foreground=accent).pack(anchor="w")
            if subtitle:
                ttk.Label(inside, text=subtitle, style="Muted.TLabel").pack(anchor="w", pady=(2, 5))
            return outer, inside

        recognized, content = card(body, "LIVE TRANSCRIPT", c["purple"])
        recognized.pack(fill="x", pady=(0, 12))
        ttk.Label(content, textvariable=self.detected, style="Card.TLabel", font=("Segoe UI Semibold", 19), wraplength=1030).pack(fill="x", pady=(5, 2))
        self.recognition_status = tk.StringVar(value="Ready for a supported sign. Lower both hands briefly between signs.")
        ttk.Label(content, textvariable=self.recognition_status, style="Muted.TLabel", wraplength=1030).pack(fill="x", pady=(3, 0))
        panels = ttk.Frame(body)
        panels.pack(fill="x", pady=(0, 12))
        panels.columnconfigure((0, 1), weight=1, uniform="video")
        camera, content = card(panels, "01  /  CAMERA TO WORDS", c["teal"])
        camera.grid(row=0, column=0, sticky="nsew", padx=(0, 7))
        camera_slot = tk.Frame(content, bg="#172443", height=310)
        camera_slot.pack(fill="x", pady=8)
        camera_slot.pack_propagate(False)
        self.camera_view = tk.Label(camera_slot, text="Opening your camera...", bg="#172443", fg="#b7c7e8", font=("Segoe UI", 13))
        self.camera_view.pack(fill="both", expand=True)
        ttk.Label(content, textvariable=self.status, style="Muted.TLabel", wraplength=470).pack(fill="x")
        ttk.Button(content, text="Next sign / retry recognition", style="Teal.TButton", command=self.translator.next_sign).pack(anchor="w", pady=(8, 0))
        video, content = card(panels, "02  /  WORDS TO SIGNS", c["purple"])
        video.grid(row=0, column=1, sticky="nsew", padx=(7, 0))
        video_slot = tk.Frame(content, bg="#201d3e", height=310)
        video_slot.pack(fill="x", pady=8)
        video_slot.pack_propagate(False)
        self.video_view = tk.Label(video_slot, text="Your words, in motion.\nType a sentence below to begin.", bg="#201d3e", fg="#d3c9fb", font=("Segoe UI", 13), justify="center")
        self.video_view.pack(fill="both", expand=True)
        ttk.Label(content, textvariable=self.play_status, style="Muted.TLabel", wraplength=470).pack(fill="x")
        self.progress = ttk.Progressbar(content, style="Sign.Horizontal.TProgressbar", maximum=100)
        self.progress.pack(fill="x", pady=(8, 0))

        composer, content = card(body, "LET'S MAKE CONVERSATION", c["purple"], "Type a sentence, or speak. We'll find the available sign videos.")
        composer.pack(fill="x", pady=(0, 12))
        controls = ttk.Frame(content, style="Card.TFrame")
        controls.pack(fill="x", pady=(5, 9))
        self.text = tk.StringVar()
        self.entry = ttk.Entry(controls, textvariable=self.text, font=("Segoe UI", 13))
        self.entry.pack(side="left", fill="x", expand=True, padx=(0, 10))
        self.entry.bind("<Return>", lambda _: self.search())
        self.search_job = None
        self.text.trace_add("write", self.schedule_search)
        ttk.Button(controls, text="Play sentence", style="Primary.TButton", command=self.search).pack(side="left", padx=(0, 7))
        self.speech_button = ttk.Button(controls, text="Speak", style="Teal.TButton", command=self.speak)
        self.speech_button.pack(side="left", padx=(0, 7))
        ttk.Button(controls, text="Stop", style="Danger.TButton", command=self.stop_playback).pack(side="left")
        self.sentence_view = tk.Text(content, height=2, wrap="word", font=("Segoe UI Semibold", 13), state="disabled", bg="#f5f3ff", fg=c["ink"], relief="flat", borderwidth=0, padx=12, pady=9, cursor="arrow", selectbackground="#d6d0fb")
        self.sentence_view.pack(fill="x")
        self.sentence_view.tag_configure("current", background="#ffe4a1", foreground="#674408")
        self.sentence_view.tag_configure("missing", foreground="#bf5067")
        self.sentence_view.tag_configure("done", foreground="#09857d")
        self.nlp_status = tk.StringVar(value="Try: What is ur name?  /  I need water  /  Where is the hospital?")
        ttk.Label(content, textvariable=self.nlp_status, style="Muted.TLabel", wraplength=1010).pack(fill="x", pady=(8, 0))
        self.continue_button = ttk.Button(content, text="Continue without AI", command=self.continue_without_ai, state="disabled")
        self.continue_button.pack(anchor="w", pady=(5, 0))
        self.speech_status = tk.StringVar(value="Speech uses your Windows default microphone.")
        ttk.Label(content, textvariable=self.speech_status, style="Muted.TLabel", wraplength=1010).pack(fill="x", pady=(5, 0))

        library, content = card(body, "YOUR SIGN LIBRARY", c["teal"])
        library.pack(fill="x")
        actions = ttk.Frame(content, style="Card.TFrame")
        actions.pack(fill="x", pady=(8, 4))
        ttk.Button(actions, text="Browse signs", style="Teal.TButton", command=self.show_library).pack(side="left", padx=(0, 7))
        self.download_button = ttk.Button(actions, text="Find missing videos", command=self.download_missing)
        self.download_button.pack(side="left", padx=(0, 7))
        ttk.Button(actions, text="Video source", command=self.open_video_source).pack(side="left", padx=(0, 7))
        ttk.Button(actions, text="Clear transcript", command=self.translator.clear).pack(side="left")
        self.library_status = tk.StringVar(value=f"{len(self.index)} source-tracked words  /  Daily life & emergency communication")
        ttk.Label(content, textvariable=self.library_status, style="Muted.TLabel", wraplength=1010).pack(fill="x", pady=(6, 0))

        device_card, content = card(settings, "CAMERA & MICROPHONE", c["teal"], "Start OBS Virtual Camera first if you are using a phone feed.")
        device_card.pack(fill="x", pady=(0, 16))
        devices = ttk.Frame(content, style="Card.TFrame")
        devices.pack(fill="x", pady=12)
        ttk.Label(devices, text="Camera", style="Card.TLabel").pack(side="left")
        self.camera_number = tk.StringVar(value="0")
        ttk.Combobox(devices, textvariable=self.camera_number, values=list(range(8)), width=5, state="readonly").pack(side="left", padx=9)
        ttk.Button(devices, text="Connect / retry", command=self.change_camera).pack(side="left", padx=(0, 25))
        ttk.Label(devices, text="Speech language", style="Card.TLabel").pack(side="left")
        self.speech_language = tk.StringVar(value="en-US")
        ttk.Combobox(devices, textvariable=self.speech_language, values=["en-US", "en-GB"], width=9, state="readonly").pack(side="left", padx=9)
        self.word_mode = tk.BooleanVar(value=False)
        ttk.Checkbutton(content, text="Focus speech recognition on one sign word", variable=self.word_mode).pack(anchor="w")
        tracking_row = ttk.Frame(content, style="Card.TFrame")
        tracking_row.pack(fill="x", pady=8)
        ttk.Label(tracking_row, text="Hand tracker", style="Card.TLabel").pack(side="left")
        self.tracking_mode = tk.StringVar(value="Fast (original)")
        tracking_choice = ttk.Combobox(tracking_row, textvariable=self.tracking_mode, values=["Fast (original)", "Full precision"], state="readonly", width=19)
        tracking_choice.pack(side="left", padx=10)
        tracking_choice.bind("<<ComboboxSelected>>", lambda event: self.change_camera())
        self.mirror_preview = tk.BooleanVar(value=False)
        ttk.Checkbutton(content, text="Mirror camera preview only (recognition input stays unmirrored)", variable=self.mirror_preview, command=self.change_mirror).pack(anchor="w")
        ttk.Label(content, text="Camera 0 is usually built-in; try 1 or 2 for OBS. Microphone input is selected in Windows Sound settings.", style="Muted.TLabel", wraplength=950).pack(anchor="w", pady=(8, 5))
        options, content = card(settings, "PLAY IT YOUR WAY", c["purple"])
        options.pack(fill="x", pady=(0, 16))
        speed_row = ttk.Frame(content, style="Card.TFrame")
        speed_row.pack(fill="x", pady=10)
        ttk.Label(speed_row, text="Video speed", style="Card.TLabel").pack(side="left")
        self.playback_speed = tk.StringVar(value="1.0")
        ttk.Combobox(speed_row, textvariable=self.playback_speed, values=["0.5", "0.75", "1.0", "1.25", "1.5"], width=7, state="readonly").pack(side="left", padx=10)
        self.auto_play = tk.BooleanVar(value=True)
        ttk.Checkbutton(content, text="Play automatically after typing pauses", variable=self.auto_play).pack(anchor="w")
        self.rewrite_missing = tk.BooleanVar(value=True)
        ttk.Checkbutton(content, text="Use pretrained NLP to rewrite sentences with missing words", variable=self.rewrite_missing).pack(anchor="w")
        ttk.Checkbutton(content, text="Enable gentle interface animations", variable=self.motion).pack(anchor="w")
        ai_card, content = card(settings, "PRETRAINED SENTENCE NLP", c["teal"], "Supported sentences play directly. Missing words trigger a local language-model rewrite.")
        ai_card.pack(fill="x", pady=(0, 16))
        ai_row = ttk.Frame(content, style="Card.TFrame")
        ai_row.pack(fill="x", pady=8)
        ttk.Label(ai_row, text="Ollama model", style="Card.TLabel").pack(side="left")
        self.sentence_model = tk.StringVar(value=DEFAULT_MODEL)
        ttk.Entry(ai_row, textvariable=self.sentence_model, width=24).pack(side="left", padx=10)
        ttk.Button(ai_row, text="Check sentence AI", command=self.check_sentence_ai).pack(side="left")
        self.ai_status = tk.StringVar(value="Checking the local NLP model. If missing, run: ollama pull qwen2.5:3b")
        ttk.Label(content, textvariable=self.ai_status, style="Muted.TLabel", wraplength=950).pack(fill="x")
        ttk.Label(content, text="Generated words must all have videos. The rewrite is shown before its videos start; review its meaning. Equivalence checks can make mistakes.", style="Muted.TLabel", wraplength=950).pack(fill="x", pady=(6, 0))
        ttk.Label(settings, text="Camera model: Accident, Call, Doctor, Help, Pain. Lower your hands between signs.\nRough-meaning playback is approximate; it does not generate grammatical ISL sentences.", foreground=c["muted"], wraplength=950).pack(anchor="w", pady=6)
        self.animation_start = time.monotonic()
        self.animated_progress = 0.0

    def animate(self):
        if self.stop.is_set():
            return
        elapsed = time.monotonic() - self.animation_start
        active = self.motion.get()
        self.signal.delete("all")
        for i in range(12):
            height = 5 + (math.sin(elapsed * 2.4 + i * 0.5) + 1) * 12 if active else 10
            self.signal.create_line(6 + i * 9, 24 - height / 2, 6 + i * 9, 24 + height / 2, fill="#85dfd0" if i < 6 else "#bca6ff", width=4, capstyle="round")
        target = min(100, max(0, (self.step_position + 1) / len(self.steps) * 100)) if self.steps else 0
        self.animated_progress += (target - self.animated_progress) * 0.25 if active else target - self.animated_progress
        self.progress.configure(value=self.animated_progress)
        if self.steps and 0 <= self.step_position < len(self.steps):
            self.sentence_view.tag_configure("current", background="#ffe4a1" if not active or math.sin(elapsed * 3) > 0 else "#fff0c5")
        self.window.after(80 if active else 250, self.animate)

    def change_camera(self):
        self.camera_source = int(self.camera_number.get())
        self.tracking_complexity = 1 if self.tracking_mode.get() == "Full precision" else 0
        self.translator.clear()
        self.camera_metrics = {"hands": 0, "fps": 0.0, "tracking_ms": 0.0}
        self.camera_changed.set()
        self.status.set("Connecting camera " + str(self.camera_source))

    def change_mirror(self):
        self.mirror_camera = self.mirror_preview.get()

    def capture(self):
        while not self.stop.is_set():
            self.camera_changed.clear()
            self.capture_session(self.camera_source)
            while not self.stop.is_set() and not self.camera_changed.wait(0.1):
                pass

    def capture_session(self, source):
        cap = None
        try:
            cap = cv2.VideoCapture(source, cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY)
            if not cap.isOpened():
                raise RuntimeError("Camera unavailable. Close other camera apps, check Windows camera permissions and restart.")
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            cap.set(cv2.CAP_PROP_FPS, 30)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            self.translator.clear()
            previous_frame = None
            with mp.solutions.hands.Hands(max_num_hands=2, model_complexity=self.tracking_complexity,
                                          min_detection_confidence=0.5, min_tracking_confidence=0.5) as hands:
                while not self.stop.is_set() and not self.camera_changed.is_set():
                    ok, frame = cap.read()
                    if not ok:
                        raise RuntimeError("Camera disconnected. Reconnect and restart.")
                    started = time.monotonic()
                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    rgb.flags.writeable = False
                    result = hands.process(rgb)
                    self.translator.feed(hand_groups(result))
                    for hand in result.multi_hand_landmarks or []:
                        mp.solutions.drawing_utils.draw_landmarks(frame, hand, mp.solutions.hands.HAND_CONNECTIONS)
                    now = time.monotonic()
                    instant_fps = 1 / max(0.001, now - previous_frame) if previous_frame is not None else 0.0
                    old_fps = self.camera_metrics["fps"]
                    self.camera_metrics = {"hands": len(result.multi_hand_landmarks or []),
                                           "fps": instant_fps if not old_fps else 0.8 * old_fps + 0.2 * instant_fps,
                                           "tracking_ms": (now - started) * 1000}
                    previous_frame = now
                    if self.mirror_camera:
                        frame = cv2.flip(frame, 1)
                    if self.events.full():
                        self.events.get_nowait()
                    self.events.put_nowait((frame, None))
        except Exception as error:
            if self.events.full():
                self.events.get_nowait()
            self.events.put_nowait((None, str(error)))
        finally:
            if cap is not None:
                cap.release()

    @staticmethod
    def show(view, frame):
        image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        image.thumbnail((max(100, min(540, view.winfo_width() - 10)), max(100, min(360, view.winfo_height() - 10))))
        view.photo = ImageTk.PhotoImage(image)
        view.configure(image=view.photo, text="")

    def poll(self):
        try:
            frame, error = self.events.get_nowait()
            if frame is not None:
                self.show(self.camera_view, frame)
            metrics = self.camera_metrics
            message = error or f"{metrics['hands']}/2 hands  |  {metrics['fps']:.0f} fps  |  tracker {metrics['tracking_ms']:.0f} ms"
            if self.status.get() != message:
                self.status.set(message)
        except queue.Empty:
            pass
        state = self.translator.status()
        detected = "Detected words: " + (state["text"].replace(" · ", "  ") or state["label"])
        if self.detected.get() != detected:
            self.detected.set(detected)
        current = f"Current recognition: {state['label']}"
        if state["score"]:
            current += f"  |  model score {state['score']:.0%}"
        if self.recognition_status.get() != current:
            self.recognition_status.set(current)
        if state["error"]:
            self.status.set(state["error"])
        try:
            spoken, error = self.speech_events.get_nowait()
            self.speech_button.configure(state="normal")
            if error:
                self.speech_status.set(error)
            else:
                self.speech_status.set(f"Heard: {spoken['text']} | Confidence: {spoken['confidence']:.0%} | {spoken['culture']}")
                if spoken["confidence"] >= 0.60:
                    self.text.set(spoken["text"])
                else:
                    self.speech_status.set("Low confidence: " + spoken["text"] + ". Try again or type the word; playback was not changed.")
        except queue.Empty:
            pass
        try:
            message = self.download_events.get_nowait()
            self.download_button.configure(state="normal")
            self.index = video_index(ROOT)
            self.library_status.set(f"{len(self.index)} words available. " + message)
        except queue.Empty:
            pass
        try:
            generation, source_text, result, error = self.rewrite_events.get_nowait()
            self.rewrite_busy = False
            if generation == self.play_generation and source_text == self.text.get():
                if error:
                    self.continue_without_ai("AI rewrite unavailable: " + error)
                else:
                    self.start_sentence(result)
        except queue.Empty:
            pass
        try:
            self.ai_status.set(self.ai_status_events.get_nowait())
        except queue.Empty:
            pass
        if self.rewrite_waiting is not None:
            remaining = self.rewrite_waiting["deadline"] - time.monotonic()
            if remaining <= 0:
                self.continue_without_ai("AI rewrite timed out")
            else:
                message = f"Finding an alternative sentence... {math.ceil(remaining)}s remaining. You can continue without AI."
                if self.play_status.get() != message:
                    self.play_status.set(message)
        self.launch_pending_rewrite()
        self.window.after(30, self.poll)

    def schedule_search(self, *_):
        self.rewrite_cancel.set()
        self.pending_rewrite = None
        self.rewrite_waiting = None
        self.continue_button.configure(state="disabled")
        if self.search_job:
            self.window.after_cancel(self.search_job)
            self.search_job = None
        if self.auto_play.get():
            self.search_job = self.window.after(1200, self.search)

    def search(self):
        if self.search_job:
            self.window.after_cancel(self.search_job)
            self.search_job = None
        self.stop_playback()
        self.index = video_index(ROOT)
        text = self.text.get()
        prepared = prepare_sign_sentence(text, self.index) if self.rewrite_missing.get() else {"steps": sentence_steps(text, self.index), "omitted": []}
        original = prepared["steps"]
        missing = [step["word"] for step in original if step["path"] is None]
        if missing and self.rewrite_missing.get():
            self.steps = original
            self.step_position = -1
            self.render_sentence()
            self.nlp_status.set("Original: " + text + " | Rewriting with available signs only...")
            self.play_status.set("Pretrained NLP is finding an alternative sentence. Camera recognition continues.")
            self.rewrite_waiting = {"text": text, "index": dict(self.index), "deadline": time.monotonic() + AI_REWRITE_WAIT_SECONDS}
            self.continue_button.configure(state="normal")
            self.pending_rewrite = (self.play_generation, text, dict(self.index), self.sentence_model.get().strip())
            self.launch_pending_rewrite()
            return
        self.start_sentence({"steps": original, "sentence": text, "rewritten": False, "omitted": prepared["omitted"]})

    def start_sentence(self, result):
        self.rewrite_waiting = None
        self.continue_button.configure(state="disabled")
        self.steps = result["steps"]
        if result.get("fallback"):
            missing = list(dict.fromkeys(step["word"] for step in self.steps if step["path"] is None))
            self.nlp_status.set("Partial playback (not an equivalent rewrite): " + result.get("reason", "AI rewrite skipped")[:150] + ". Missing: " + ", ".join(missing))
            self.ai_status.set(result.get("reason", "AI rewrite skipped"))
        elif result.get("rewritten"):
            self.nlp_status.set("NLP paraphrase: " + result["sentence"] + " | " + result["model"] + " | Meaning check passed; review meaning")
        else:
            self.nlp_status.set("Original sentence: " + result["sentence"] + " | No AI rewrite")
        if result.get("omitted"):
            self.nlp_status.set(self.nlp_status.get() + " | Grammar words omitted: " + ", ".join(result["omitted"]))
        self.step_position = -1
        self.played_count = 0
        self.failed_count = 0
        self.render_sentence()
        self.library_status.set(f"{len(self.index)} words available locally")
        self.next_video()

    def continue_without_ai(self, reason="AI rewrite skipped by user"):
        waiting = self.rewrite_waiting
        if waiting is None:
            return
        if waiting["text"] != self.text.get() or self.stop.is_set():
            self.rewrite_waiting = None
            self.continue_button.configure(state="disabled")
            return
        # Invalidate late AI replies so they cannot interrupt partial playback.
        self.play_generation += 1
        self.rewrite_cancel.set()
        self.pending_rewrite = None
        prepared = prepare_sign_sentence(waiting["text"], waiting["index"])
        self.start_sentence({"steps": prepared["steps"], "omitted": prepared["omitted"],
                             "sentence": waiting["text"], "rewritten": False,
                             "fallback": True, "reason": reason})

    def launch_pending_rewrite(self):
        if self.rewrite_busy or self.pending_rewrite is None or self.stop.is_set():
            return
        job = self.pending_rewrite
        self.pending_rewrite = None
        self.rewrite_busy = True
        cancel = threading.Event()
        self.rewrite_cancel = cancel
        threading.Thread(target=self.rewrite_worker, args=(*job, cancel), daemon=True).start()

    def rewrite_worker(self, generation, text, index, model, cancel):
        try:
            result = rewrite_sentence(text, index, model=model, cancelled=cancel.is_set)
            self.rewrite_events.put((generation, text, result, None))
        except Exception as error:
            self.rewrite_events.put((generation, text, None, str(error)))

    def check_sentence_ai(self):
        model = self.sentence_model.get().strip()
        self.ai_status.set("Checking local sentence model...")
        def check():
            try:
                self.ai_status_events.put(warm_model(model))
            except Exception as error:
                self.ai_status_events.put(str(error))
        threading.Thread(target=check, daemon=True).start()

    def stop_playback(self):
        self.play_generation += 1
        self.rewrite_cancel.set()
        self.pending_rewrite = None
        self.rewrite_waiting = None
        self.continue_button.configure(state="disabled")
        if self.search_job:
            self.window.after_cancel(self.search_job)
            self.search_job = None
        if self.player:
            self.player.release()
            self.player = None
        self.play_status.set("Playback stopped")

    def render_sentence(self):
        self.sentence_view.configure(state="normal")
        self.sentence_view.delete("1.0", "end")
        for i, step in enumerate(self.steps):
            tag = "current" if i == self.step_position else "missing" if step["path"] is None else "done" if i < self.step_position else ""
            self.sentence_view.insert("end", step["word"] + "  ", tag)
        self.sentence_view.configure(state="disabled")

    def next_video(self):
        self.step_position += 1
        self.render_sentence()
        if self.step_position >= len(self.steps):
            self.play_status.set(f"Sentence complete: {self.played_count} signs played, {self.failed_count} missing/unreadable words" if self.steps else "Type a sentence to begin")
            return
        step = self.steps[self.step_position]
        word, path = step["word"], step["path"]
        prefix = f"Word {self.step_position + 1}/{len(self.steps)}: {word}"
        if path is None:
            self.failed_count += 1
            self.play_status.set(prefix + " — no video available; continuing")
            self.video_view.configure(image="", text="Missing sign video: " + word)
            self.advance_after(800)
            return
        self.play_status.set(prefix + (f" → {step['label']}" if word != step["label"] else ""))
        self.library_status.set("ISL dictionary reference via re-encoded mirror | Source and checksum checked")
        self.player = cv2.VideoCapture(str(path))
        ok, frame = self.player.read()
        if not ok:
            self.player.release()
            self.player = None
            self.failed_count += 1
            self.play_status.set(prefix + " — video cannot be read; continuing")
            self.video_view.configure(image="", text="Unreadable video: " + word)
            self.advance_after(800)
            return
        self.played_count += 1
        self.show(self.video_view, frame)
        self.schedule_frame(self.player)

    def schedule_frame(self, player):
        fps = player.get(cv2.CAP_PROP_FPS)
        speed = float(self.playback_speed.get())
        self.window.after(round(1000 / ((fps if 1 <= fps <= 120 else 25) * speed)), lambda: self.play_frame(player))

    def advance_after(self, delay):
        generation = self.play_generation
        self.window.after(delay, lambda: self.next_video() if generation == self.play_generation and not self.stop.is_set() else None)

    def play_frame(self, player):
        if self.player is not player or self.stop.is_set():
            return
        ok, frame = player.read()
        if not ok:
            player.release()
            self.player = None
            self.advance_after(180)
            return
        self.show(self.video_view, frame)
        self.schedule_frame(player)

    def show_library(self):
        self.index = video_index(ROOT)
        self.library_status.set(f"{len(self.index)} words available locally")
        popup = tk.Toplevel(self.window)
        popup.title("Available sign videos")
        popup.geometry("420x480")
        popup.configure(background=self.colors["bg"])
        query = tk.StringVar()
        ttk.Label(popup, text="Search downloaded signs. Double-click to play.").pack(padx=10, pady=8)
        ttk.Entry(popup, textvariable=query).pack(fill="x", padx=10)
        words = tk.Listbox(popup, font=("Segoe UI", 14), exportselection=False, background="white", foreground=self.colors["ink"], selectbackground=self.colors["purple"], selectforeground="white", relief="flat", borderwidth=0, highlightthickness=1, highlightbackground="#e0e4f3")
        words.pack(fill="both", expand=True, padx=10, pady=10)
        def refresh(*_):
            words.delete(0, "end")
            for word in sorted(self.index):
                if query.get().casefold() in word:
                    words.insert("end", "thank you" if word == "thankyou" else word)
        def play(_=None):
            selection = words.curselection()
            if selection:
                self.text.set(words.get(selection[0]))
                self.search()
        query.trace_add("write", refresh)
        words.bind("<Double-Button-1>", play)
        ttk.Button(popup, text="Play selected sign", command=play).pack(pady=6)
        refresh()

    def open_video_source(self):
        if not 0 <= self.step_position < len(self.steps):
            self.library_status.set("Play a sign first, then open its source.")
            return
        label = self.steps[self.step_position]["label"]
        record = video_sources(ROOT).get(label, {})
        if label in video_index(ROOT):
            webbrowser.open(record["url"])
        else:
            self.library_status.set("No verified source record for this sign.")

    def download_missing(self):
        self.index = video_index(ROOT)
        missing = list(dict.fromkeys(s["label"] for s in prepare_sign_sentence(self.text.get(), self.index)["steps"] if s["path"] is None))
        if not missing:
            self.library_status.set("All sentence words have local videos, or the sentence is empty.")
            return
        self.download_button.configure(state="disabled")
        self.library_status.set("Searching online for: " + ", ".join(missing))
        threading.Thread(target=self.download_worker, args=(missing,), daemon=True).start()

    def download_worker(self, words):
        try:
            self.download_process = subprocess.Popen([sys.executable, str(ROOT / "download_sign_videos.py"), *words],
                cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
            output, _ = self.download_process.communicate(timeout=600)
            (ROOT / "video_download.log").write_bytes(output)
            self.download_events.put("Search finished. Press Play sentence to use downloaded videos. Details: video_download.log" if self.download_process.returncode == 0 else "Some videos could not be downloaded. See video_download.log; press Play to refresh.")
        except Exception as error:
            if self.download_process and self.download_process.poll() is None:
                self.download_process.kill()
                self.download_process.communicate()
            self.download_events.put(str(error))

    def speak(self):
        self.speech_button.configure(state="disabled")
        self.speech_status.set("Listening for up to 12 seconds. Speak clearly near the Windows default microphone.")
        language, focused = self.speech_language.get(), self.word_mode.get()
        words = sorted(self.index)
        threading.Thread(target=self.recognize_speech, args=(language, focused, words), daemon=True).start()

    def recognize_speech(self, language, focused, words):
        script = """$ErrorActionPreference='Stop'
Add-Type -AssemblyName System.Speech
$culture = [System.Globalization.CultureInfo]::GetCultureInfo('__CULTURE__')
$info = [System.Speech.Recognition.SpeechRecognitionEngine]::InstalledRecognizers() | Where-Object { $_.Culture.Name -eq $culture.Name } | Select-Object -First 1
if ($null -eq $info) { throw 'Selected speech language is not installed.' }
$r = [System.Speech.Recognition.SpeechRecognitionEngine]::new([string]$info.Id)
try {
 $r.SetInputToDefaultAudioDevice()
 if (__FOCUSED__) {
  $words = '__WORDS__' | ConvertFrom-Json
  $choices = [System.Speech.Recognition.Choices]::new([string[]]$words)
  $builder = [System.Speech.Recognition.GrammarBuilder]::new()
  $builder.Culture = $culture
  $builder.Append($choices)
  $r.LoadGrammar([System.Speech.Recognition.Grammar]::new($builder))
 } else { $r.LoadGrammar((New-Object System.Speech.Recognition.DictationGrammar)) }
 $r.InitialSilenceTimeout = [TimeSpan]::FromSeconds(10)
 $r.BabbleTimeout = [TimeSpan]::FromSeconds(10)
 $r.EndSilenceTimeout = [TimeSpan]::FromMilliseconds(900)
 $result = $r.Recognize([TimeSpan]::FromSeconds(12))
 if ($null -eq $result) { throw 'No speech recognized. Try again or type your words.' }
 [Console]::OutputEncoding = [System.Text.Encoding]::UTF8
 @{text=$result.Text; confidence=$result.Confidence; culture=$r.RecognizerInfo.Culture.Name} | ConvertTo-Json -Compress
} finally { $r.Dispose() }
"""
        phrases = ["thank you" if w == "thankyou" else w for w in words]
        script = script.replace("__CULTURE__", language).replace("__FOCUSED__", "$true" if focused else "$false").replace("__WORDS__", json.dumps(phrases).replace("'", "''"))
        try:
            self.speech_process = subprocess.Popen(["powershell.exe", "-NoProfile", "-Command", script],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, creationflags=subprocess.CREATE_NO_WINDOW)
            output, error = self.speech_process.communicate(timeout=20)
            if self.speech_process.returncode:
                raise RuntimeError("Windows speech recognition unavailable. Check your microphone and installed speech language, or type instead.")
            self.speech_events.put((json.loads(output.decode("utf-8-sig")), None))
        except Exception as error:
            if self.speech_process and self.speech_process.poll() is None:
                self.speech_process.kill()
                self.speech_process.communicate()
            self.speech_events.put((None, str(error)))

    def close(self):
        self.stop.set()
        self.rewrite_cancel.set()
        if self.download_process and self.download_process.poll() is None:
            self.download_process.kill()
        if self.speech_process and self.speech_process.poll() is None:
            self.speech_process.kill()
        if self.player:
            self.player.release()
        self.translator.close()
        for timer in self.window.tk.splitlist(self.window.tk.call("after", "info")):
            self.window.after_cancel(timer)
        self.window.destroy()


if __name__ == "__main__":
    App(tk.Tk()).window.mainloop()
