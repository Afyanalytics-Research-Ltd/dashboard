"""
Afya DataHub - Django Settings
Healthcare Analytics Platform
"""

import os
import logging.handlers
from pathlib import Path
from dotenv import load_dotenv
from django.contrib.messages import constants as messages

load_dotenv()

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

# ---------------------------------------------------------------------------
# Security
# ---------------------------------------------------------------------------

SECRET_KEY = os.getenv('SECRET_KEY', 'django-insecure-change-me-in-production')
DEBUG = os.getenv('DEBUG', 'False').strip().lower() in ('true', '1', 'yes', 'on')

# settings.py — add/update these

ALLOWED_HOSTS = [
    'datahub.afyaanalytics.com',
    'localhost',
    '127.0.0.1',
    '0.0.0.0',
    # Compose service name: Redash's afya_databend runner calls
    # http://web:8000/core/api/warehouse/translate/ over dashboard-net
    # (REDASH_TRANSLATE_URL) - without this every Databend query 400s.
    'web',
    '2c97-129-222-187-199.ngrok-free.app',
    '8fa2-105-164-5-177.ngrok-free.app'
]

CSRF_TRUSTED_ORIGINS = [
    'https://datahub.afyaanalytics.com',
    'http://localhost:8000',
    'http://127.0.0.1:8000',
    'https://2c97-129-222-187-199.ngrok-free.app',
    'https://8fa2-105-164-5-177.ngrok-free.app'
]

# Add this — CORS was missing the ngrok origin
CORS_ALLOWED_ORIGINS = [
    'https://datahub.afyaanalytics.com',
    'http://localhost:8000',
    'http://127.0.0.1:8000',
    'https://2c97-129-222-187-199.ngrok-free.app',
    'https://8fa2-105-164-5-177.ngrok-free.app'
]

# The public hostname this deployment is served on (production:
# datahub.afyaanalytics.com, staging: datapipelines.afyaanalytics.ai). Set
# DOMAIN in the server's .env — the same value nginx and scripts/deploy.sh use.
SITE_DOMAIN = os.getenv('DOMAIN', '').strip().lower()
if SITE_DOMAIN and SITE_DOMAIN not in ALLOWED_HOSTS:
    ALLOWED_HOSTS.append(SITE_DOMAIN)
    CSRF_TRUSTED_ORIGINS.append(f'https://{SITE_DOMAIN}')
    CORS_ALLOWED_ORIGINS.append(f'https://{SITE_DOMAIN}')

# Or for dev, just allow everything:
# CORS_ALLOW_ALL_ORIGINS = True
# ---------------------------------------------------------------------------
# Applications
# ---------------------------------------------------------------------------

INSTALLED_APPS = [
    # daphne must be first to override runserver with ASGI
    'daphne',
    'django.contrib.admin',
    'django.contrib.auth',
    'django.contrib.contenttypes',
    'django.contrib.sessions',
    'django.contrib.messages',
    'django.contrib.staticfiles',
    # Third-party
    'rest_framework',
    'rest_framework_simplejwt',
    'drf_spectacular',
    'django_filters',
    'channels',
    'django_celery_beat',
    # Local apps
    'core',
    'authentication',
    'analytics_app',
    'warehouse',
    'airflow_ui',
    'self_service',
    'agents',
    'corsheaders',
    'catalog',
    'forecasting',
    'browser_automation',
    'redash_ui',
    'warehouse_studio',
    'wandb_ui',
    'n8n_studio',
    'connect_studio',
]

# ---------------------------------------------------------------------------
# Middleware
# ---------------------------------------------------------------------------
MIDDLEWARE = [
    "corsheaders.middleware.CorsMiddleware",  # must be first
    'django.middleware.security.SecurityMiddleware',
    'django.contrib.sessions.middleware.SessionMiddleware',
    'django.middleware.common.CommonMiddleware',
    'django.middleware.csrf.CsrfViewMiddleware',
    'django.contrib.auth.middleware.AuthenticationMiddleware',
    'django.contrib.messages.middleware.MessageMiddleware',
    'django.middleware.clickjacking.XFrameOptionsMiddleware',
    'core.middleware.AuditLogMiddleware',
    'core.middleware.RequestLoggingMiddleware',
]

ROOT_URLCONF = 'airflow_dashboard.urls'

# ---------------------------------------------------------------------------
# Templates
# ---------------------------------------------------------------------------
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "sk-...").strip()

CUBE_API_URL = os.getenv("CUBE_API_URL", "http://localhost:4000").strip()
CUBE_API_TOKEN = os.getenv("CUBE_API_TOKEN", "your-cube-api-secret").strip()
ANALYTICS_TEAM_EMAIL = os.getenv("ANALYTICS_TEAM_EMAIL", "data@afya.ai").strip()

# ---------------------------------------------------------------------------
# Spreadsheet analyst (warehouse/agent + warehouse/analyst_views.py)
# ---------------------------------------------------------------------------
ANALYST_MODEL = os.getenv("ANALYST_MODEL", "gpt-4.1").strip()
ANALYST_EXEC_TIMEOUT = int(os.getenv("ANALYST_EXEC_TIMEOUT", "30"))
ANALYST_MAX_TOOL_ROUNDS = int(os.getenv("ANALYST_MAX_TOOL_ROUNDS", "12"))
ANALYST_SESSION_TTL = int(os.getenv("ANALYST_SESSION_TTL", "1800"))
ANALYST_SESSION_CACHE_SIZE = int(os.getenv("ANALYST_SESSION_CACHE_SIZE", "8"))
ANALYST_MAX_HISTORY_MESSAGES = int(os.getenv("ANALYST_MAX_HISTORY_MESSAGES", "40"))
ANALYST_MAX_UPLOAD_BYTES = int(os.getenv("ANALYST_MAX_UPLOAD_BYTES", str(50 * 1024 * 1024)))

# ---------------------------------------------------------------------------
# Dynamic chart generation for the main analytics chatbot (agents/chart_codegen.py)
# LLM writes matplotlib code against the already-fetched, already access-scoped
# Cube result; the same AST-validated, timeout-guarded sandbox used by the
# spreadsheet analyst (warehouse/agent/sandbox.py) executes it. Falls back to
# the deterministic agents/charts.py:build_chart() on any failure.
# ---------------------------------------------------------------------------
CHART_CODEGEN_MODEL = os.getenv("CHART_CODEGEN_MODEL", "gpt-4o-mini").strip()
CHART_CODEGEN_TIMEOUT = int(os.getenv("CHART_CODEGEN_TIMEOUT", "8"))
CHART_CODEGEN_MAX_ROWS = int(os.getenv("CHART_CODEGEN_MAX_ROWS", "2000"))

TEMPLATES = [
    {
        'BACKEND': 'django.template.backends.django.DjangoTemplates',
        'DIRS': [BASE_DIR / 'templates'],
        'APP_DIRS': True,
        'OPTIONS': {
            'context_processors': [
                'django.template.context_processors.debug',
                'django.template.context_processors.request',
                'django.contrib.auth.context_processors.auth',
                'django.contrib.messages.context_processors.messages',
                'core.context_processors.notifications',
                'core.context_processors.brand_settings',
                'core.context_processors.module_access',
                'core.context_processors.open_tickets',
            ],
        },
    },
]

WSGI_APPLICATION = 'airflow_dashboard.wsgi.application'
ASGI_APPLICATION = 'airflow_dashboard.asgi.application'
WHAPI_TOKEN = os.getenv("WHAPI_TOKEN", "your-whapi-channel-token").strip()
WHAPI_URL = os.getenv("WHAPI_URL", "https://gate.whapi.cloud").strip()
# ---------------------------------------------------------------------------
# Database
# ---------------------------------------------------------------------------

if DEBUG:
    DATABASES = {
        'default': {
            'ENGINE': 'django.db.backends.sqlite3',
            'NAME': BASE_DIR / 'db.sqlite3',
        }
    }
else:
    DATABASES = {
        'default': {
            'ENGINE': 'django.db.backends.postgresql',
            'NAME': os.environ.get('POSTGRES_DBNAME', '').strip(),
            'USER': os.environ.get('POSTGRES_USERNAME', '').strip(),
            'PASSWORD': os.environ.get('POSTGRES_PASSWORD', '').strip(),
            'HOST': os.environ.get('POSTGRES_HOST', 'localhost').strip(),
            'PORT': os.environ.get('POSTGRES_PORT', '5432').strip(),
            # 0 = close the connection at the end of each request. The server runs one thread per request
            # (runserver / ASGI thread pool), so persistent connections were never reused: each thread left its
            # own idle connection behind until Postgres hit max_connections=100 and every request 500'd
            # ("too many clients", prod 2026-11-30). Override with DB_CONN_MAX_AGE only behind a real pooler.
            'CONN_MAX_AGE': int(os.environ.get('DB_CONN_MAX_AGE', '0')),
            'CONN_HEALTH_CHECKS': True,
            'OPTIONS': {
                'connect_timeout': 10,
            },
        }
    }

DEFAULT_AUTO_FIELD = 'django.db.models.BigAutoField'

# ---------------------------------------------------------------------------
# Password validation
# ---------------------------------------------------------------------------

AUTH_PASSWORD_VALIDATORS = [
    {'NAME': 'django.contrib.auth.password_validation.UserAttributeSimilarityValidator'},
    {'NAME': 'django.contrib.auth.password_validation.MinimumLengthValidator'},
    {'NAME': 'django.contrib.auth.password_validation.CommonPasswordValidator'},
    {'NAME': 'django.contrib.auth.password_validation.NumericPasswordValidator'},
]

# ---------------------------------------------------------------------------
# Internationalisation
# ---------------------------------------------------------------------------

LANGUAGE_CODE = 'en-us'
TIME_ZONE = 'Africa/Nairobi'
USE_I18N = True
USE_TZ = True

# ---------------------------------------------------------------------------
# Static & Media files
# ---------------------------------------------------------------------------

STATIC_URL = 'static/'
STATIC_ROOT = '/usr/src/app/static'
STATICFILES_DIRS = [
    BASE_DIR / 'static',
]

MEDIA_URL = '/media/'
MEDIA_ROOT = '/usr/src/app/media'

# ---------------------------------------------------------------------------
# Authentication
# ---------------------------------------------------------------------------

LOGIN_URL = '/auth/login/'
LOGIN_REDIRECT_URL = '/analytics/'
LOGOUT_REDIRECT_URL = '/auth/login/'

# ---------------------------------------------------------------------------
# External Services
# ---------------------------------------------------------------------------

GOOGLE_SERVICE_ACCOUNT_FILE = os.getenv('GOOGLE_SERVICE_ACCOUNT_FILE', '').strip()

STREAMLIT_BASE_URL = os.getenv(
    'STREAMLIT_BASE_URL',
    'http://localhost:8501'
).rstrip('/')

# Browser-facing Redash URL (used to build iframe embed src's — must be
# reachable from the user's browser, not just from inside the docker network).
REDASH_BASE_URL = os.getenv(
    'REDASH_BASE_URL',
    'http://localhost:5050'
).rstrip('/')

# Admin-user API key used server-side to provision Redash Groups/Data
# Sources per facility (see analytics_app/management/commands/provision_redash_facility.py).
REDASH_ADMIN_API_KEY = os.getenv('REDASH_ADMIN_API_KEY', '').strip().strip('"')

# Server-side Redash URL for the Analytics Studio proxy (redash_ui). Inside
# docker this is usually http://redash-server:5000; defaults to the base URL.
REDASH_API_URL = os.getenv('REDASH_API_URL', REDASH_BASE_URL).rstrip('/')
REDASH_TIMEOUT = float(os.getenv('REDASH_TIMEOUT', '60'))

# Model Studio (wandb_ui) -> self-hosted W&B Server (docker-compose.wandb.yaml).
# WANDB_BASE_URL is server-side (inside docker: http://wandb-local:8080);
# WANDB_HOST_URL is the URL W&B advertises to SDK clients and in file links.
WANDB_BASE_URL = os.getenv('WANDB_BASE_URL', 'http://localhost:8090').rstrip('/')
WANDB_HOST_URL = os.getenv('WANDB_HOST_URL', WANDB_BASE_URL).rstrip('/')
WANDB_API_KEY = os.getenv('WANDB_API_KEY', '').strip().strip('"')
WANDB_TIMEOUT = float(os.getenv('WANDB_TIMEOUT', '60'))

# Automation Studio (n8n_studio) -> n8n public API (docker-compose.n8n.yaml).
# N8N_API_URL is server-side (inside docker: http://n8n-container:5678, plus the
# N8N_PATH prefix if n8n runs under one). N8N_API_KEY comes from n8n -> Settings ->
# n8n API. N8N_STUDIO_EMAIL/PASSWORD (optional) enable manual runs + live node catalog.
N8N_API_URL = os.getenv('N8N_API_URL', 'http://localhost:5679').rstrip('/')
N8N_API_KEY = os.getenv('N8N_API_KEY', '').strip().strip('"')
N8N_PUBLIC_URL = os.getenv('N8N_PUBLIC_URL', os.getenv('N8N_EDITOR_BASE_URL', N8N_API_URL)).rstrip('/')
N8N_WEBHOOK_URL = os.getenv('N8N_WEBHOOK_URL', N8N_PUBLIC_URL).rstrip('/')
N8N_TIMEOUT = float(os.getenv('N8N_TIMEOUT', '60'))
N8N_STUDIO_EMAIL = os.getenv('N8N_STUDIO_EMAIL', '').strip()
N8N_STUDIO_PASSWORD = os.getenv('N8N_STUDIO_PASSWORD', '').strip().strip('"')

AIRFLOW_BASE_URL = os.getenv('AIRFLOW_BASE_URL', 'https://datapipelines.afyaanalytics.com').rstrip('/')
# Browser-facing Airflow URL for "open in Airflow" links (defaults to the base URL).
AIRFLOW_PUBLIC_URL = os.getenv('AIRFLOW_PUBLIC_URL', 'https://datapipelines.afyaanalytics.com').rstrip('/')
AIRFLOW_USERNAME = os.getenv('AIRFLOW_USERNAME', 'airflow').strip().strip('"')
AIRFLOW_PASSWORD = os.getenv('AIRFLOW_PASSWORD', 'airflow').strip().strip('"')
AIRFLOW_TIMEOUT = float(os.getenv('AIRFLOW_TIMEOUT', '30'))

SNOWFLAKE_ACCOUNT = os.getenv('SNOWFLAKE_ACCOUNT', '').strip()
SNOWFLAKE_USER = os.getenv('SNOWFLAKE_USER', '').strip()
SNOWFLAKE_PASSWORD = os.getenv('SNOWFLAKE_PASSWORD', '').strip()
SNOWFLAKE_WAREHOUSE = os.getenv('SNOWFLAKE_WAREHOUSE', '').strip()
SNOWFLAKE_DATABASE = os.getenv('SNOWFLAKE_DATABASE', '').strip()
SNOWFLAKE_SCHEMA = os.getenv('SNOWFLAKE_SCHEMA', 'PUBLIC').strip()

# Databend HTTP handler (docker-compose.databend.yaml) — reached from inside
# the docker network, not the browser, so the container/service name is fine.
DATABEND_HTTP_URL = os.getenv('DATABEND_HTTP_URL', 'http://databend:8000').rstrip('/')
DATABEND_USER = os.getenv('DATABEND_USER', 'databend').strip()
DATABEND_PASSWORD = os.getenv('DATABEND_PASSWORD', '').strip()

# Platform backend switches (System Settings -> Warehouse / LLM provider;
# afya_backends/). The *_BACKEND / *_PROVIDER env vars are only the default
# used before a superuser first flips the switch.
WAREHOUSE_BACKEND = os.getenv('WAREHOUSE_BACKEND', 'snowflake').strip().lower()
LLM_PROVIDER_DEFAULT = os.getenv('LLM_PROVIDER_DEFAULT', 'api').strip().lower()
OLLAMA_HOST = os.getenv('OLLAMA_HOST', 'http://localhost:11434').strip()
OLLAMA_MODEL = os.getenv('OLLAMA_MODEL', 'llama3.1').strip()
# Shared secret for machine-to-machine calls into Django (Redash's Databend
# query runner translating Snowflake SQL, Cube polling the active warehouse).
AFYA_INTERNAL_API_TOKEN = os.getenv('AFYA_INTERNAL_API_TOKEN', '').strip()
# How Redash (inside dashboard-net) reaches Databend and this app's
# translate endpoint - written into the Databend data sources it creates.
REDASH_DATABEND_URL = os.getenv('REDASH_DATABEND_URL', 'http://databend:8000').strip()
REDASH_TRANSLATE_URL = os.getenv('REDASH_TRANSLATE_URL', 'http://web:8000/core/api/warehouse/translate/').strip()

# Browserbase (browserbase.com) — hosted headless-browser SaaS, used by the
# browserbase app's SDK client. No self-hosted URL: the SDK talks to
# api.browserbase.com directly, and the live-view iframe src returned by
# their API points at their own domain (loaded straight in the user's
# browser, not proxied through this app or nginx).
BROWSERBASE_API_KEY = os.getenv('BROWSERBASE_API_KEY', '').strip()
BROWSERBASE_PROJECT_ID = os.getenv('BROWSERBASE_PROJECT_ID', '').strip()

# MCP server (docker-compose.mcp-browserbase.yaml) that wraps Browserbase as
# agent tools (start/navigate/act/extract/observe/end) over Streamable HTTP.
# Reached from inside the docker network — see browser_automation/mcp_client.py.
BROWSERBASE_MCP_URL = os.getenv(
    'BROWSERBASE_MCP_URL', 'http://mcp-browserbase:8931/mcp'
).strip()

# Persistent Browserbase Context — see BROWSERBASE_CONTEXT_ID's comment in
# .env. Shared by both browser_automation/services.py (direct SDK sessions)
# and the mcp-browserbase container, so a login made in either place carries
# over to the other.
BROWSERBASE_CONTEXT_ID = os.getenv('BROWSERBASE_CONTEXT_ID', '').strip()

# Bright Data external proxy (Kenya) — see BRIGHTDATA_PROXY_SERVER's comment
# in .env for why this exists instead of Browserbase's own geo-proxy.
BRIGHTDATA_PROXY_SERVER = os.getenv('BRIGHTDATA_PROXY_SERVER', '').strip()
BRIGHTDATA_PROXY_USERNAME = os.getenv('BRIGHTDATA_PROXY_USERNAME', '').strip()
BRIGHTDATA_PROXY_PASSWORD = os.getenv('BRIGHTDATA_PROXY_PASSWORD', '').strip()

# ---------------------------------------------------------------------------
# Email
# ---------------------------------------------------------------------------

EMAIL_BACKEND = os.getenv(
    'EMAIL_BACKEND',
    'django.core.mail.backends.smtp.EmailBackend'
).strip()
EMAIL_HOST = os.getenv('EMAIL_HOST', 'smtp.gmail.com').strip()
EMAIL_PORT = int(os.getenv('EMAIL_PORT', '587').strip())
EMAIL_USE_TLS = os.getenv('EMAIL_USE_TLS', 'True').lower() in ('true', '1', 'yes')
EMAIL_HOST_USER = os.getenv('EMAIL_HOST_USER', '').strip()
EMAIL_HOST_PASSWORD = os.getenv('EMAIL_HOST_PASSWORD', '').strip()
DEFAULT_FROM_EMAIL = os.getenv('DEFAULT_FROM_EMAIL', 'noreply@afyaanalytics.com').strip()

# ---------------------------------------------------------------------------
# Django REST Framework
# ---------------------------------------------------------------------------

REST_FRAMEWORK = {
    'DEFAULT_AUTHENTICATION_CLASSES': [
        'rest_framework_simplejwt.authentication.JWTAuthentication',
        'rest_framework.authentication.SessionAuthentication',
    ],
    'DEFAULT_PERMISSION_CLASSES': [
        'rest_framework.permissions.IsAuthenticated',
    ],
    'DEFAULT_FILTER_BACKENDS': [
        'django_filters.rest_framework.DjangoFilterBackend',
        'rest_framework.filters.SearchFilter',
        'rest_framework.filters.OrderingFilter',
    ],
    'DEFAULT_PAGINATION_CLASS': 'rest_framework.pagination.PageNumberPagination',
    'PAGE_SIZE': 20,
    'DEFAULT_SCHEMA_CLASS': 'drf_spectacular.openapi.AutoSchema',
    'DEFAULT_RENDERER_CLASSES': [
        'rest_framework.renderers.JSONRenderer',
        'rest_framework.renderers.BrowsableAPIRenderer',
    ],
    'DATETIME_FORMAT': '%Y-%m-%dT%H:%M:%SZ',
}

# ---------------------------------------------------------------------------
# DRF Spectacular (OpenAPI / Swagger)
# ---------------------------------------------------------------------------

SPECTACULAR_SETTINGS = {
    'TITLE': 'Afya DataHub API',
    'DESCRIPTION': 'Healthcare Analytics Platform API — powering data-driven decisions across facilities.',
    'VERSION': '1.0.0',
    'SERVE_INCLUDE_SCHEMA': False,
    'SWAGGER_UI_SETTINGS': {
        'deepLinking': True,
        'persistAuthorization': True,
        'displayOperationId': True,
    },
    'COMPONENT_SPLIT_REQUEST': True,
    'SORT_OPERATIONS': False,
    'TAGS': [
        {'name': 'auth', 'description': 'Authentication endpoints'},
        {'name': 'core', 'description': 'Core platform resources'},
        {'name': 'analytics', 'description': 'Analytics dashboards'},
        {'name': 'warehouse', 'description': 'Data warehouse'},
        {'name': 'pipelines', 'description': 'Airflow pipeline management'},
    ],
}

# ---------------------------------------------------------------------------
# Simple JWT
# ---------------------------------------------------------------------------

from datetime import timedelta

SIMPLE_JWT = {
    'ACCESS_TOKEN_LIFETIME': timedelta(hours=1),
    'REFRESH_TOKEN_LIFETIME': timedelta(days=7),
    'ROTATE_REFRESH_TOKENS': True,
    'BLACKLIST_AFTER_ROTATION': False,
    'AUTH_HEADER_TYPES': ('Bearer',),
    'USER_ID_FIELD': 'id',
    'USER_ID_CLAIM': 'user_id',
}

# ---------------------------------------------------------------------------
# Messages → Bootstrap alert classes
# ---------------------------------------------------------------------------

MESSAGE_TAGS = {
    messages.DEBUG: 'secondary',
    messages.INFO: 'info',
    messages.SUCCESS: 'success',
    messages.WARNING: 'warning',
    messages.ERROR: 'danger',
}

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

LOG_DIR = BASE_DIR / 'logs'
LOG_DIR.mkdir(exist_ok=True)

LOGGING = {
    'version': 1,
    'disable_existing_loggers': False,
    'formatters': {
        'verbose': {
            'format': '{levelname} {asctime} {module} {process:d} {thread:d} {message}',
            'style': '{',
        },
        'simple': {
            'format': '{levelname} {asctime} {module}: {message}',
            'style': '{',
        },
    },
    'handlers': {
        'console': {
            'class': 'logging.StreamHandler',
            'formatter': 'simple',
        },
        'file': {
            'class': 'logging.handlers.RotatingFileHandler',
            'filename': BASE_DIR / 'logs/afya_datahub.log',
            'maxBytes': 10 * 1024 * 1024,  # 10 MB
            'backupCount': 10,
            'formatter': 'verbose',
        },
    },
    'root': {
        'handlers': ['console', 'file'],
        'level': 'INFO',
    },
    'loggers': {
        'django': {
            'handlers': ['console', 'file'],
            'level': 'WARNING',
            'propagate': False,
        },
        'django.request': {
            'handlers': ['console', 'file'],
            'level': 'ERROR',
            'propagate': False,
        },
        'authentication': {
            'handlers': ['console', 'file'],
            'level': 'DEBUG',
            'propagate': False,
        },
        'analytics_app': {
            'handlers': ['console', 'file'],
            'level': 'DEBUG',
            'propagate': False,
        },
        'warehouse': {
            'handlers': ['console', 'file'],
            'level': 'DEBUG',
            'propagate': False,
        },
        'airflow_ui': {
            'handlers': ['console', 'file'],
            'level': 'DEBUG',
            'propagate': False,
        },
        'core': {
            'handlers': ['console', 'file'],
            'level': 'DEBUG',
            'propagate': False,
        },
        'self_service': {
            'handlers': ['console', 'file'],
            'level': 'DEBUG',
            'propagate': False,
        },
        'agents': {
            'handlers': ['console', 'file'],
            'level': 'DEBUG',
            'propagate': False,
        },
    },
}

# ---------------------------------------------------------------------------
# Brand / App settings (exposed to templates via context processor)
# ---------------------------------------------------------------------------

AFYA_BRAND = {
    'APP_NAME': 'Afya DataHub',
    'TAGLINE': 'Empowering Healthcare with Data',
    'COLORS': {
        'blue': '#0072CE',
        'teal': '#0BB99F',
        'cool_blue': '#003467',
        'orange': '#f5a623',
        'amber': '#D97706',
    },
    'SUPPORT_EMAIL': 'data@afya.ai',
    'VERSION': '2.0.0',
}

# ---------------------------------------------------------------------------
# Session
# ---------------------------------------------------------------------------

SESSION_COOKIE_AGE = 86400  # 24 hours
SESSION_COOKIE_SECURE = not DEBUG
CSRF_COOKIE_SECURE = not DEBUG

# ---------------------------------------------------------------------------
# Reverse proxy trust (nginx terminates TLS; Django itself is only ever
# reached over plain HTTP inside the docker network — see
# nginx/templates/django_project.template, which sets X-Forwarded-Proto on
# every proxied location). Without this, request.is_secure() is always
# False behind the proxy, which breaks secure-cookie logic above and any
# https:// URL Django generates for itself (e.g. redirects).
# ---------------------------------------------------------------------------
SECURE_PROXY_SSL_HEADER = ('HTTP_X_FORWARDED_PROTO', 'https')
USE_X_FORWARDED_HOST = True

# ---------------------------------------------------------------------------
# Django Channels — Self-Service Analytics WebSocket
# ---------------------------------------------------------------------------

_REDIS_URL = os.getenv('REDIS_URL', '').strip()

if _REDIS_URL:
    CHANNEL_LAYERS = {
        'default': {
            'BACKEND': 'channels_redis.core.RedisChannelLayer',
            'CONFIG': {'hosts': [_REDIS_URL]},
        }
    }
else:
    # In-memory layer: suitable for single-process dev; not shared across workers
    CHANNEL_LAYERS = {
        'default': {
            'BACKEND': 'channels.layers.InMemoryChannelLayer',
        }
    }

# ---------------------------------------------------------------------------
# Celery — background tasks (agents/tasks.py: Agent Configuration's
# "Generate Missing Metrics" / "Rebuild Embeddings" buttons — both make
# several slow LLM/embedding calls, too slow to run in a request/response
# cycle). Broker/backend default to the `redis` service already defined in
# docker-compose.yaml / docker-compose.dev.yaml, on the same `dashboard-net`
# network as `web` — no new infrastructure, override via env if deployed
# differently.
# ---------------------------------------------------------------------------

CELERY_BROKER_URL = os.getenv('CELERY_BROKER_URL', 'redis://redis:6379/1')
CELERY_RESULT_BACKEND = os.getenv('CELERY_RESULT_BACKEND', CELERY_BROKER_URL)
CELERY_ACCEPT_CONTENT = ['json']
CELERY_TASK_SERIALIZER = 'json'
CELERY_RESULT_SERIALIZER = 'json'
CELERY_TIMEZONE = TIME_ZONE
CELERY_RESULT_EXPIRES = 60 * 60 * 24  # 24 hours — enough to check a result the next morning

# Runs a task synchronously in-process (no broker/worker needed) when set —
# for local dev without docker-compose's redis service running. Off by
# default so production always actually queues instead of silently blocking.
CELERY_TASK_ALWAYS_EAGER = os.getenv('CELERY_TASK_ALWAYS_EAGER', 'false').strip().lower() == 'true'

# django_celery_beat's DatabaseScheduler reads PeriodicTask rows (created by
# browser_automation's ScheduledBrowserTask forms) instead of a static
# schedule — lets "run this every day at 4pm" be configured from the UI
# without a code deploy. Only takes effect for a `celery beat` process
# started with this scheduler (see docker-compose.celery.yaml).
CELERY_BEAT_SCHEDULER = 'django_celery_beat.schedulers:DatabaseScheduler'
