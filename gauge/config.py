"""Configuration for Gauge.

Everything lives under a single data directory (default ``./data`` next to where you run
``gauge``). Settings are stored as JSON so they are easy to edit by hand on Windows.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Optional

from pydantic import BaseModel, Field, model_validator

DEFAULT_DATA_DIR = Path(os.environ.get("GAUGE_DATA_DIR", "data"))


class ClaudeConfig(BaseModel):
    """Claude, Anthropic's model, reached over the internet with your own API key (docs/CLAUDE.md).

    It is the one part of Gauge that costs money and sends text off this computer, so nothing here is
    used until you connect a key, and teaching stays off until you switch it on yourself."""

    model: str = "claude-opus-5-5"  # claude-opus-5-5 | claude-sonnet-5-5 | claude-haiku-5-5 | claude-fable-5-2
    effort: str = "medium"  # how hard it thinks when it writes for Gauge: low | medium | high | xhigh | max
    teach: bool = False  # Claude teaches GaugeLM: it leads the school until the day's limit is reached
    teach_effort: str = "low"  # how hard it thinks when it teaches (lessons are short; low keeps them cheap)
    terms_ok: bool = False  # you read Anthropic's terms on training models with Claude's output and take that decision
    daily_usd: float = 2.0  # Gauge stops asking Claude once today's estimated spending reaches this; 0 = no limit
    max_tokens: int = 16000  # the most one answer may run to, thinking included
    fallbacks: bool = True  # let Anthropic re-run a declined request on the model it recommends for that case


class HelpersConfig(BaseModel):
    """Free AI helpers: hosted models with a free allowance that can teach GaugeLM and check its work
    (docs/HELPERS.md). None is used until you connect it and answer its question yourself."""

    # id -> {"model": ..., "terms_ok": bool, "teach": bool, "check": bool, "daily": int, "base_url": (ones you added)}
    providers: dict[str, dict] = Field(default_factory=dict)
    daily_requests: int = 0  # the most requests per helper per day; 0 = each helper's own careful default
    rest_minutes: int = 30  # how long a helper that says "too many requests" is left alone
    check_after_chapter: bool = True  # when GaugeLM writes a chapter, have a checker read it (needs a helper or a local model)
    check_pieces: int = 3  # how many passages of a chapter are checked
    check_panel: int = 2  # how many different checkers read each passage, when there are that many


class LLMConfig(BaseModel):
    """Local LLM endpoint settings. Ollama is the default; any OpenAI-compatible server works."""

    provider: str = "ollama"  # "ollama" | "openai" (LM Studio, llama.cpp server, vLLM...) | "native" | "claude" | "fake"
    base_url: str = "http://localhost:11434"
    model: str = "llama3.1:8b"
    embed_model: str = "nomic-embed-text"
    api_key: str = ""  # only needed for some OpenAI-compatible servers
    temperature: float = 0.9
    max_tokens: int = 3000
    timeout_seconds: int = 600
    # Execution. num_ctx is sent on every call: Ollama's default (2-4k) silently truncates long
    # prompts. 8192 fits a full draft prompt; raise it if you have the VRAM.
    num_ctx: int = 8192
    keep_alive: str = "30m"  # keep weights loaded between calls / daemon cycles ("-1" = forever)
    fast_model: str = ""  # small model for JSON work (briefs, reviews, memory, critic); "" = main model
    parallel: int = 4  # concurrent character calls; match OLLAMA_NUM_PARALLEL
    retries: int = 3
    retry_backoff_seconds: float = 2.0
    structured_output: bool = True  # JSON-schema constrained output when the server supports it
    native_dir: str = ""  # filled in by GaugeConfig.load: where the built-in GaugeLM lives
    cache: bool = False  # cache deterministic/bookkeeping LLM calls to avoid paying twice for the same request
    cache_dir: str = ""  # filled in by GaugeConfig.load
    native_device: str = "cpu"  # filled in by GaugeConfig.load from native.device
    copy_guard: bool = True  # GaugeLM may not carry on a run of words copied from its training text (copyguard.py)
    use_gpu: bool = True  # filled in by GaugeConfig.load: false keeps the downloaded model on the processor
    claude: Optional[ClaudeConfig] = Field(default=None, exclude=True)  # filled in by GaugeConfig.load: the claude settings
    claude_dir: str = ""  # filled in by GaugeConfig.load: where the record of Claude spending is kept


class NativeConfig(BaseModel):
    """GaugeLM, the built-in model (llm.provider = "native"). Sizes are for a desktop CPU."""

    size: str = "tiny"  # tiny | small | medium | large (see gauge native presets); overrides below when set
    n_layer: int = 4
    n_head: int = 4
    n_embd: int = 256
    n_kv_head: int = 2
    block_size: int = 256
    vocab_size: int = 4096
    arch: str = "llama"  # llama (RMSNorm, RoPE, SwiGLU, GQA) | gpt (legacy)
    device: str = "auto"  # auto | cuda | cpu  (cuda needs: pip install cupy-cuda12x)
    steps: int = 2000
    batch_size: int = 8
    accum_steps: int = 2
    lr: float = 6e-4
    chat_weight: int = 3
    daemon_steps: int = 200  # continue-training steps per daemon cycle on new material
    daemon_minutes: int = 20  # time budget per cycle
    distill_rows: int = 200  # teacher answers to collect per `gauge native distill` run
    after_chapter_minutes: int = 0  # Studio: train GaugeLM this many minutes after each chapter (0 = off)
    teachers: list[str] = Field(default_factory=list)  # local models that teach GaugeLM; empty = every chat model installed
    # Teachers that are not on this computer (any OpenAI-compatible address). Excerpts of your library are sent to
    # them, so none is used unless listed here with "terms_ok": true: {"name", "base_url", "model", "api_key_env"}.
    outside_teachers: list[dict] = Field(default_factory=list)
    tutor: bool = True  # have a teacher mark and correct GaugeLM's own attempts, and drill what it is worst at
    word_exercises: int = 300  # word exercises made from the library each training session (0 = none)
    pair_drill: int = 1000  # right-and-wrong questions GaugeLM answers, then is marked on, each session (0 = none)
    pairs_target: int = 0  # right-and-wrong pairs to make from your library; 0 = every distinct pair it can give
    pair_test_every: int = 100  # while training, GaugeLM tests itself every this many steps (0 = never)
    pair_test_size: int = 1000  # held-out pairs in each self-test (never drilled or trained on)
    pairs_starter: bool = True  # use the 1,100,000 pairs made from public-domain books that ship with Gauge
    library_only: bool = False  # train only on your library: no teacher, no model-written examples or chapters
    # The starter rows written for Gauge by Claude (see native/seed_lessons.py). Off until you switch it on:
    # whether training on an AI provider's output suits your use is your decision.
    seed_data: bool = False
    memory_check: bool = True  # refuse a size that will not fit in the memory Gauge can see; off = let the machine decide


class ComputeConfig(BaseModel):
    """Sensing GPUs and using the other machines you own (gauge worker)."""

    auto_device: bool = True  # re-scan each daemon cycle and switch GaugeLM to a GPU when one appears
    # The device switch: which sensed devices Gauge may use, e.g. ["gpu0"], ["gpu0", "gpu1"] or ["cpu"].
    # Empty = automatic (the best graphics card that is ready, otherwise the processor).
    devices: list[str] = Field(default_factory=list)
    token: str = ""  # shared secret for your workers; `gauge compute token` generates one
    announce_port: int = 47631
    worker_port: int = 47632
    discover_seconds: float = 3.0
    distributed_training: bool = True  # use live workers for native training rounds
    pool_generation: bool = True  # spread LLM calls over workers that serve a model
    capacity_percent: int = 20  # the most of each device Gauge may use (this computer and every linked worker); 100 = no limit


class CodeConfig(BaseModel):
    """Bots and self-modification."""

    bots_enabled: bool = True  # the daemon runs scheduled bots
    max_fix_rounds: int = 2  # how many times the Engineer may rewrite a bot whose tests fail
    self_heal: bool = False  # let the daemon turn recurring errors into tested proposals
    auto_apply: bool = False  # apply proposals that pass tests without a human (off by default; keep it off unless you trust it)
    min_recurrences: int = 3  # an error must repeat this often before self-heal proposes a fix
    mutation_check: bool = False  # after a proposal passes tests, mutate the changed code to prove the tests cover it
    mutation_min_score: float = 0.5  # a proposal whose tests kill fewer than this fraction of mutants is blocked
    mutation_max_mutants: int = 8  # mutants per changed file (each re-runs the suite, so keep it small)


class SecurityConfig(BaseModel):
    """Defences. See docs/SECURITY.md."""

    injection_action: str = "scrub"  # scrub | flag | drop: what to do with instruction-shaped text in ingested content
    verify_each_cycle: bool = True  # check the sealed source tree at the start of every daemon cycle
    auto_lockdown: bool = True  # the sentinel switches risky automation off when the threat level reaches lockdown
    allow_public_workers: bool = False  # workers accept only private-network peers unless true
    max_request_bytes: int = 256 * 1024 * 1024
    rate_limit_per_minute: int = 120
    auth_lockout_failures: int = 10  # failed tokens from one peer before it is ignored for a while
    scan_generated_code: bool = True
    semantic_injection: bool = False  # a model-based second opinion on prompt injection, past what regex can catch (slower, non-deterministic)
    scan_dependencies: bool = True  # flag non-stdlib / unknown / typosquat-looking imports in generated code
    bots_network_default: bool = False  # bots get network only when their manifest says so
    active_defense_level: int = 0  # 0 passive .. 3 high: how hard Gauge pushes back on its OWN machine (tarpit, honeytokens, decoys, evidence)
    active_defense_auto: bool = True  # escalate the active-defence level with the sentinel's threat level
    drill_rounds: int = 8  # rounds of adversarial self-play in `gauge security drill` (attacks and defence params vary each round)
    locked: bool = False
    locked_reason: str = ""
    locked_previous: dict[str, bool] = Field(default_factory=dict)


class IngestConfig(BaseModel):
    user_agent: str = "Gauge/0.1 (open-source web novel research tool)"
    request_delay_seconds: float = 2.5
    max_chapters_per_novel: int = 400
    max_novels_per_run: int = 25
    respect_robots_txt: bool = True


class LearnConfig(BaseModel):
    target: str = "log_followers"  # see gauge.learn.engagement.TARGETS
    ridge_alpha: float = 1.0
    exemplar_count: int = 200
    min_chapters_for_training: int = 30
    absorb_per_cycle: int = 8  # chapters turned into technique cards per daemon cycle (needs the LLM)
    # Learning from your own serial.
    project_model_min_chapters: int = 30  # labelled chapters before a per-project model overrides the corpus model
    bandit_enabled: bool = True  # tune prompt settings per project by reward (Thompson sampling)
    self_preference_pairs: bool = True  # record draft-vs-accepted pairs for fine-tuning
    lessons_in_prompt: int = 5  # recurring lessons shown to the writer


class WriteConfig(BaseModel):
    target_chapter_words: int = 2200
    reach_length: bool = True  # carry a chapter on until it is about as long as asked (models tend to stop short)
    best_of: int = 1  # write each piece of a chapter this many times and keep the best (no-model judging); 1 = once
    chronicle: bool = True  # keep the story's permanent record (digests, facts, who appeared where) and brief the writer from it
    effort: str = "normal"  # quick | normal | deep | maximum: one dial over attempts, revisions and alternatives (write/effort.py)
    max_revisions: int = 2
    min_acceptable_score: float = 0.62
    exemplars_in_prompt: int = 4
    # Characters as independent agents: scene briefs before drafting, in-character review after.
    characters_enabled: bool = True
    max_active_characters: int = 5
    character_review: bool = True
    character_weight: float = 0.2  # share of the chapter score that comes from in-character consistency
    carry_characters: bool = False  # seed new characters from the cross-book memory (scars, habits, grudges)
    character_examples: int = 2  # finished sheets from the character school shown when a character is created
    character_repair: bool = True  # check a new character against the blueprint and fill the gaps once
    min_mentions_for_review: int = 2  # characters named fewer times than this skip review/memory (protagonist never skips)
    checkpoint_drafts: bool = True  # save raw drafts so a crash never loses a generation
    # The World agent: physics, weather, crowds and consequences, present in every scene.
    world_enabled: bool = True
    world_agency: float = 0.6  # 0 = pure backdrop, 1 = the world constantly intervenes
    world_weight: float = 0.1  # share of the chapter score from world-consistency review
    # Creativity.
    muse_enabled: bool = True
    muse_directions: int = 3  # alternative directions proposed before each outline extension
    techniques_in_prompt: int = 3  # technique cards shown to the drafter
    novelty_weight: float = 0.15  # share of the chapter score from novelty against earlier chapters
    retention_weight: float = 0.0  # share of the chapter score from retention-curve shape (hook/mid-spike/cliff); 0 = off
    realism_weight: float = 0.0  # share of the chapter score from sensory grounding and show-dont-tell; 0 = off
    world_realism: bool = False  # ground the World agent in the real world (geography, weather, procedures) rather than inventing
    grounding: bool = False  # the Scout gathers sensory/procedural texture for each scene (needs research enabled)
    ab_titles: bool = False  # generate several chapter titles and keep the best-scoring one
    ab_hooks: bool = False  # generate several opening hooks and offer the best in the draft brief
    # Scene improv: present characters play the scene out before it is written.
    improv_enabled: bool = True
    improv_rounds: int = 2
    improv_max_cast: int = 4
    # Author persona blend: 0 = write like the data, 1 = write like the author persona.
    persona_blend: float = 0.5
    # Rebel craft mode: conventions are suggestions. Breaks rules of craft only, never rules about people.
    rebel: bool = False
    rebel_level: float = 0.6


class ResearchConfig(BaseModel):
    """The Scout's open sources. No keys, polite delays, everything cached in the database."""

    enabled: bool = True
    sources: list[str] = Field(default_factory=lambda: ["wikipedia", "wikivoyage", "gutenberg"])  # + "arxiv", "climate", "searx"
    respect_robots_txt: bool = True  # arxiv and climate APIs are robots-disallowed; set false knowingly to use them
    searx_url: str = ""  # your own SearXNG instance, e.g. http://localhost:8080 (adds general web search)
    max_queries_per_chapter: int = 3
    results_per_query: int = 3
    cache_days: int = 30
    request_delay_seconds: float = 1.5  # api.wikimedia.org rate-limits anonymous clients; be gentle
    fact_check: bool = True  # verify up to 3 real-world claims per draft
    dossier_on_create: bool = True  # look up the bible's proper nouns and trades when a project is created


class AgentsConfig(BaseModel):
    """Independent story agents (the writing room). Each may be switched off; `profile` is a shortcut."""

    profile: str = "full"  # full | lean (cheap agents only) | off
    weight: float = 0.25  # share of the chapter score that comes from the council
    reader_panel: bool = True
    showrunner: bool = True
    archivist: bool = True
    schemer: bool = True
    line_editor: bool = True
    packager: bool = True
    theme_keeper: bool = True
    sensitivity: bool = True
    pacing: bool = True
    librarian: bool = True
    comedian: bool = True  # attaches only when the genre or tone is comic
    scout: bool = True  # searches open sources for real-world detail (see research settings)
    voice_coach: bool = True  # measures whether characters sound alike
    readability: bool = True  # measures burstiness, syllable load and paragraph rhythm; smooth-to-read as a number
    suitability: bool = True  # checks each chapter against the audience contract below
    arc_keeper: bool = True  # tracks the bible's long arc and flags when a serial drifts from it
    sensory: bool = True  # grounds scenes in the senses; flags told-emotion and filter words
    continuity: bool = True  # checks physical/time-of-day/season consistency
    craft_editor: bool = True  # line-craft: clichés, weak verb+adverb, on-the-nose dialogue, tense drift, anachronisms
    cast_tracker: bool = True  # keeps the ensemble alive: flags absent cast, flat wants/needs, frozen relationships
    structure: bool = True  # try-fail cost, conflict, cliffhanger variety and structural beat placement
    world_auditor: bool = True  # tracks timeline, season/weather, injuries, props and travel across the serial
    world_rules: str = ""  # your world's rules, one per line: 'never: <phrase>' / 'always: <phrase> when <trigger>'
    known_places: list[str] = Field(default_factory=list)  # named places, to sharpen the travel-time check
    thriller_craft: bool = True  # crime/thriller/mystery craft: suspense, fair-play clues, menace, expert register (attaches for dark genres)
    thriller_clues: list[str] = Field(default_factory=list)  # the key clues the solution rests on (fair-play)
    thriller_red_herrings: list[str] = Field(default_factory=list)  # misdirections that must be dispelled
    thriller_reveal_chapter: int = 0  # chapter the truth is revealed; 0 = unset (fair-play checked there)
    thriller_domains: list[str] = Field(default_factory=list)  # register to carry: forensic, criminology, psychology, deception, engineering, tradecraft, special_ops, firearms, close_quarters
    thriller_signature: list[str] = Field(default_factory=list)  # the antagonist's signature/MO lexicon, to keep consistent
    thriller_secrets: list[str] = Field(default_factory=list)  # secrets to hold back, 'phrase @ CHAPTER' (a mole's name, a blown cover, the twist)
    thriller_covers: list[str] = Field(default_factory=list)  # cover identities, 'RealName = Alias'; flags an accidental shared alias
    thread_keeper: bool = True  # tracks subplots (dropped threads) and foreshadow->payoff across the serial
    subplots: list[str] = Field(default_factory=list)  # B-plots, 'label: keyword, keyword'; flagged when dormant too long
    subplot_gap: int = 5  # chapters a subplot may be absent before it reads as dropped
    foreshadow: list[str] = Field(default_factory=list)  # setups, 'plant text -> payoff text'; payoff must follow a plant
    sensitivity_rules: str = ""  # your platform's content rules, pasted
    sensitivity_categories: list[str] = Field(default_factory=list)
    block_on_sensitivity: bool = False  # severe flags force a revision instead of a warning
    # Audience contract for the Suitability Checker.
    suitability_platform: str = ""  # free text, e.g. "Royal Road", "Wattpad"
    suitability_age_band: str = "teen"  # all | teen | adult (sets a reading-ease floor)
    suitability_heat_max: int = 1  # 0 none, 1 mild, 2 moderate, 3 explicit
    suitability_content_lines: list[str] = Field(default_factory=list)  # phrases that must never appear
    suitability_block: bool = False  # a crossed content line forces a revision instead of a warning


class NewsdeskConfig(BaseModel):
    """Trend discovery and original commentary, published on a schedule. See docs/NEWSDESK.md."""

    enabled: bool = False  # the daemon runs a newsdesk cycle each loop
    interval_minutes: int = 30  # at most one piece published per interval
    max_per_day: int = 24
    languages: list[str] = Field(default_factory=lambda: ["en", "es", "fr", "de", "ja", "pt"])  # Wikipedia editions to watch
    feeds: list[str] = Field(default_factory=list)  # RSS/Atom feeds you choose (headlines + summaries + links only)
    target_language: str = "English"  # translate research into this
    drafts_per_cycle: int = 2  # new trending topics drafted per cycle
    project: str = ""  # the site project that published pieces go into
    byline: str = ""  # your name or an owned pen name
    voice: str = "punchy"
    comedic: bool = True
    auto_publish: bool = False  # publish clean pieces without review (anything with a checkable claim still waits)
    max_source_overlap: float = 0.25  # more than this share of a source reproduced = too close; flagged


class ServerConfig(BaseModel):
    """Run Gauge headless and drive it over HTTP — on a home server, a VPS or a container. See docs/DEPLOY.md."""

    host: str = "127.0.0.1"  # loopback by default; 0.0.0.0 exposes it to the network (needs a token and a warning)
    port: int = 8800
    token: str = ""  # required for every API call; generated and printed on first start if empty
    enabled: bool = False


class DaemonConfig(BaseModel):
    cycle_minutes: int = 180
    write_after_learning: bool = False
    active_project: str = ""
    error_budget: int = 10  # unresolved errors allowed per window before the daemon holds its automation; 0 = off
    error_window_hours: int = 24  # the rolling window the budget is counted over
    max_backoff: int = 4  # when the budget is exhausted, sleep this many times longer between cycles


class LibraryConfig(BaseModel):
    """The book finder: Gauge looks online for out-of-copyright novels to add to its library."""

    finder: bool = False  # look by itself: at the start of a training session and in the daemon, when it is due
    finder_books: int = 3  # novels to add per run
    finder_hours: float = 24.0  # how long to wait between runs it starts by itself
    finder_max_mb: float = 300.0  # the most text the finder may add in total
    finder_max_book_mb: float = 6.0  # a single book larger than this is passed over
    finder_topics: list[str] = Field(default_factory=list)  # catalogue topics you want searched first, e.g. "sea stories"
    finder_languages: list[str] = Field(default_factory=lambda: ["en"])


class LogsConfig(BaseModel):
    structured: bool = True  # also write every log record as a JSON line to <data>/logs/gauge.jsonl
    max_mb: int = 5  # rotate the file at this size
    backups: int = 3  # rotated files to keep


CONFIG_VERSION = 1  # bump when a migration is added to GaugeConfig._migrate


class GaugeConfig(BaseModel):
    data_dir: str = str(DEFAULT_DATA_DIR)
    config_version: int = CONFIG_VERSION  # stamped on save; _migrate upgrades older files on load
    seed: Optional[int] = None  # when set, makes a run reproducible (seeds RNGs and the prompt bandit)
    dry_run: bool = False  # hold every outward-facing or hard-to-undo action (same as `gauge --dry-run`)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    ingest: IngestConfig = Field(default_factory=IngestConfig)
    learn: LearnConfig = Field(default_factory=LearnConfig)
    write: WriteConfig = Field(default_factory=WriteConfig)
    daemon: DaemonConfig = Field(default_factory=DaemonConfig)
    agents: AgentsConfig = Field(default_factory=AgentsConfig)
    research: ResearchConfig = Field(default_factory=ResearchConfig)
    native: NativeConfig = Field(default_factory=NativeConfig)
    compute: ComputeConfig = Field(default_factory=ComputeConfig)
    code: CodeConfig = Field(default_factory=CodeConfig)
    security: SecurityConfig = Field(default_factory=SecurityConfig)
    newsdesk: NewsdeskConfig = Field(default_factory=NewsdeskConfig)
    server: ServerConfig = Field(default_factory=ServerConfig)
    logs: LogsConfig = Field(default_factory=LogsConfig)
    library: LibraryConfig = Field(default_factory=LibraryConfig)
    claude: ClaudeConfig = Field(default_factory=ClaudeConfig)
    helpers: HelpersConfig = Field(default_factory=HelpersConfig)

    @model_validator(mode="after")
    def _share_claude_settings(self) -> GaugeConfig:
        """The model factory is handed only `llm`, so it carries a reference to the Claude settings and to
        the folder where Claude's spending is recorded."""
        self.llm.claude = self.claude
        if not self.llm.claude_dir:
            self.llm.claude_dir = str(self.root)
        return self

    @property
    def security_dir(self) -> Path:
        return self.root / "security"

    @property
    def bots_dir(self) -> Path:
        return self.root / "bots"

    @property
    def self_dir(self) -> Path:
        return self.root / "self"

    @property
    def knowledge_dir(self) -> Path:
        return self.models_dir / "knowledge"

    @property
    def native_dir(self) -> Path:
        return self.models_dir / "native"

    # ---- paths -------------------------------------------------------------
    @property
    def root(self) -> Path:
        return Path(self.data_dir)

    @property
    def db_path(self) -> Path:
        return self.root / "gauge.sqlite3"

    @property
    def models_dir(self) -> Path:
        return self.root / "models"

    @property
    def projects_dir(self) -> Path:
        return self.root / "projects"

    @property
    def config_path(self) -> Path:
        return self.root / "config.json"

    def ensure_dirs(self) -> None:
        for p in (self.root, self.models_dir, self.projects_dir):
            p.mkdir(parents=True, exist_ok=True)

    # ---- persistence -------------------------------------------------------
    def save(self) -> Path:
        self.ensure_dirs()
        self.config_path.write_text(json.dumps(self.model_dump(), indent=2), encoding="utf-8")
        return self.config_path

    @staticmethod
    def _migrate(raw: dict[str, Any]) -> dict[str, Any]:
        """Upgrade an older config dict in place. New fields get defaults from pydantic automatically;
        this is for renames and value changes. Each step bumps config_version. Unknown future versions
        are left as-is (a newer Gauge wrote them)."""
        v = int(raw.get("config_version", 0))
        # Example of the pattern (no-op today): if v < 2: rename/convert; v = 2
        raw["config_version"] = max(v, CONFIG_VERSION)
        return raw

    @classmethod
    def load(cls, data_dir: Optional[str | Path] = None) -> GaugeConfig:
        root = Path(data_dir) if data_dir else DEFAULT_DATA_DIR
        path = root / "config.json"
        if path.exists():
            # utf-8-sig: Windows tools (PowerShell 5.1, Notepad) save UTF-8 with a byte-order mark.
            raw: dict[str, Any] = json.loads(path.read_text(encoding="utf-8-sig"))
            raw["data_dir"] = str(root)
            raw = cls._migrate(raw)
            cfg = cls(**raw)
        else:
            cfg = cls(data_dir=str(root))
        cfg.llm.native_dir = str(cfg.native_dir)
        cfg.llm.native_device = cfg.native.device
        chosen = [str(k).lower() for k in cfg.compute.devices]
        cfg.llm.use_gpu = not chosen or any(k.startswith("gpu") for k in chosen)
        cfg.llm.cache_dir = str(cfg.models_dir / "llm_cache")
        cfg.llm.claude = cfg.claude
        cfg.llm.claude_dir = str(cfg.root)
        return cfg
