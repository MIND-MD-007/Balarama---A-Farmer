balarama/                          # Root project folder
│
├── balarama_app/                  # Core app logic
│   ├── __init__.py
│   ├── ui.py                      # Streamlit frontend (chat interface)
│   ├── persona.py                 # Persona definitions (elder brother style)
│   ├── knowledge.py               # Knowledge base utilities (Phase 1 JSON, Phase 2 RAG)
│   ├── llm.py                     # LLM connectors (Ollama, HuggingFace)
│   ├── translator.py              # Indic language support (IndicTrans2 / NLLB)
│   ├── market.py                  # Market price fetcher (Agmarknet / eNAM)
│   ├── weather.py                 # Weather alerts (IMD / OpenWeather)
│   └── utils.py                   # Shared helpers (logging, caching, etc.)
│
├── data/                          # All static / expandable data
│   ├── knowledge_base.json        # Small in-memory DB for crop issues (expand later)
│   ├── crop_recommendation.json   # Dataset for soil/climate → crops
│   └── persona_templates.json     # Persona variations (farmer, officer, FPO)
│
├── config/                        # Configurations (easy switching)
│   ├── settings.yaml              # API keys, language defaults, feature toggles
│   └── logging.conf               # Logging setup
│
├── tests/                         # Unit tests (pytest)
│   ├── test_llm.py
│   ├── test_kb.py
│   └── test_translator.py
│
├── notebooks/                     # Jupyter notebooks (experiments, ML models)
│   └── crop_recommendation.ipynb
│
├── requirements.txt               # Python dependencies
├── run.sh                         # Linux/Mac runner (streamlit + env setup)
├── run.bat                        # Windows runner
└── README.md                      # Documentation
