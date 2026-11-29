"""Curated canonical skill names used to create interpretable synthetic examples."""

from __future__ import annotations

from typing import Mapping


SKILL_TAXONOMY: dict[str, dict[str, tuple[str, ...]]] = {
    "software development": {
        "languages": (
            "Python", "Java", "C++", "C#", "Go", "Rust", "Kotlin", "Swift",
            "Ruby", "PHP", "Scala", "Elixir",
        ),
        "frameworks": (
            "Spring Boot", ".NET", "Django", "Flask", "Ruby on Rails",
            "Laravel", "FastAPI", "Express.js",
        ),
        "engineering": (
            "REST APIs", "GraphQL", "microservices", "system design",
            "distributed systems", "concurrency", "design patterns",
            "unit testing", "integration testing", "API security",
        ),
    },
    "data and machine learning": {
        "machine learning": (
            "machine learning", "deep learning", "natural language processing",
            "computer vision", "recommender systems", "generative AI",
            "feature engineering", "model evaluation",
            "hyperparameter tuning", "MLOps", "PyTorch", "TensorFlow",
            "scikit-learn", "XGBoost", "LightGBM",
        ),
        "data": (
            "pandas", "NumPy", "Jupyter", "Apache Spark", "data warehousing",
            "data pipelines", "data visualization", "statistics", "probability",
            "experiment design", "time series", "neural networks", "embeddings",
            "causal inference", "data quality",
        ),
    },
    "web and frontend": {
        "languages": ("JavaScript", "TypeScript", "HTML", "CSS"),
        "frameworks": (
            "React", "Vue.js", "Angular", "Svelte", "Next.js", "Nuxt",
            "Remix", "Redux", "Zustand", "Tailwind CSS", "Sass",
        ),
        "web engineering": (
            "Web Components", "Vite", "Webpack", "responsive design",
            "web accessibility", "browser APIs", "frontend performance",
            "Playwright", "Cypress", "Jest", "Storybook", "design systems",
            "server-side rendering", "progressive web apps", "web security",
        ),
    },
    "DevOps and cloud": {
        "cloud": (
            "Amazon Web Services", "Microsoft Azure", "Google Cloud Platform",
            "Kubernetes", "Docker", "Terraform", "Ansible", "Helm",
            "CloudFormation", "Pulumi", "serverless computing",
        ),
        "platform engineering": (
            "Linux administration", "Bash scripting", "Git", "GitHub Actions",
            "Jenkins", "GitLab CI", "Prometheus", "Grafana",
            "OpenTelemetry", "service mesh", "Argo CD", "identity and access management",
            "cloud networking", "DNS management", "Nginx",
            "incident response", "site reliability engineering",
            "observability", "secrets management",
        ),
    },
    "marketing": {
        "channels": (
            "search engine optimization", "search engine marketing",
            "content marketing", "email marketing", "paid social",
            "social media management", "influencer marketing",
            "affiliate marketing", "lifecycle marketing", "demand generation",
            "lead generation", "growth marketing",
        ),
        "strategy and analytics": (
            "marketing automation", "Google Analytics", "Google Ads",
            "Meta Ads", "conversion rate optimization", "market research",
            "brand strategy", "copywriting", "campaign management",
            "attribution modeling", "marketing analytics",
            "customer segmentation", "HubSpot", "Marketo",
            "Salesforce Marketing Cloud", "customer data platforms",
            "marketing operations", "landing page optimization",
        ),
    },
    "finance and accounting": {
        "accounting": (
            "accounting", "financial reporting", "GAAP", "IFRS",
            "accounts payable", "accounts receivable", "general ledger",
            "account reconciliation", "tax preparation", "audit",
            "internal controls", "SOX compliance", "payroll accounting",
            "cost accounting", "revenue recognition", "month-end close",
        ),
        "finance": (
            "financial modeling", "budgeting", "financial forecasting",
            "variance analysis", "treasury", "cash flow analysis",
            "company valuation", "discounted cash flow", "Excel",
            "financial analysis", "QuickBooks", "NetSuite", "SAP FI",
            "risk management", "capital planning",
        ),
    },
    "human resources": {
        "people operations": (
            "talent acquisition", "recruitment", "candidate sourcing",
            "interview facilitation", "applicant tracking systems", "HRIS",
            "Workday", "BambooHR", "employee onboarding",
            "employee relations", "performance management",
            "compensation analysis", "benefits administration",
            "workforce planning", "learning and development",
            "organizational development", "succession planning",
        ),
        "employee experience": (
            "people analytics", "labor law", "DEI programs",
            "change management", "employee engagement",
            "HR policy development", "HR compliance",
            "conflict resolution", "job analysis", "employer branding",
            "HR operations", "background screening", "leave administration",
        ),
    },
    "sales": {
        "selling": (
            "B2B sales", "B2C sales", "account management",
            "sales operations", "pipeline management", "sales prospecting",
            "sales negotiation", "consultative selling", "sales forecasting",
            "CRM", "salesforce CRM", "HubSpot CRM", "sales enablement",
            "lead qualification", "outbound sales", "inbound sales",
            "territory planning", "key account strategy",
        ),
        "revenue and customer growth": (
            "customer success", "upselling", "cross-selling",
            "revenue operations", "MEDDIC", "relationship building",
            "customer retention", "channel sales", "proposal writing",
            "contract management", "product demonstrations",
            "quota attainment", "renewal management",
        ),
    },
    "design": {
        "research and experience": (
            "UX research", "user interviews", "usability testing",
            "information architecture", "interaction design", "UI design",
            "prototyping", "wireframing", "Figma", "Sketch", "Adobe XD",
            "user journey mapping", "service design", "user flows",
            "usability evaluation",
        ),
        "visual and product design": (
            "Adobe Photoshop", "Adobe Illustrator", "Adobe InDesign",
            "motion design", "animation", "typography", "color theory",
            "layout design", "accessibility design", "content design",
            "product design", "iconography", "design critique",
            "visual storytelling", "brand identity design",
        ),
    },
    "operations": {
        "process and delivery": (
            "process improvement", "Lean", "Six Sigma",
            "supply chain management", "inventory management", "logistics",
            "procurement", "vendor management", "project management",
            "program management", "quality assurance", "quality management",
            "SOP development", "process mapping", "root cause analysis",
            "business process management",
        ),
        "planning and control": (
            "operations analytics", "KPI development", "capacity planning",
            "demand planning", "business continuity", "risk assessment",
            "facilities management", "customer support operations",
            "workforce scheduling", "compliance management",
            "resource allocation", "service level management",
            "change control", "operational reporting",
        ),
    },
}


ALIASES: dict[str, str] = {
    "js": "JavaScript",
    "javascript": "JavaScript",
    "ts": "TypeScript",
    "ml": "machine learning",
    "machine-learning": "machine learning",
    "nlp": "natural language processing",
    "cv": "computer vision",
    "sklearn": "scikit-learn",
    "scikit learn": "scikit-learn",
    "tf": "TensorFlow",
    "pytorch": "PyTorch",
    "k8s": "Kubernetes",
    "kube": "Kubernetes",
    "aws": "Amazon Web Services",
    "azure": "Microsoft Azure",
    "gcp": "Google Cloud Platform",
    "google cloud": "Google Cloud Platform",
    "react.js": "React",
    "vue": "Vue.js",
    "next": "Next.js",
    "seo": "search engine optimization",
    "sem": "search engine marketing",
    "cro": "conversion rate optimization",
    "gaap": "GAAP",
    "ifrs": "IFRS",
    "ap": "accounts payable",
    "ar": "accounts receivable",
    "hris": "HRIS",
    "ats": "applicant tracking systems",
    "crm": "CRM",
    "b2b": "B2B sales",
    "b2c": "B2C sales",
    "ux": "UX research",
    "ui": "UI design",
    "terraform": "Terraform",
}


RELATED_SKILL_GROUPS: dict[str, tuple[str, ...]] = {
    "programming languages": (
        "Python", "Java", "C++", "C#", "Go", "Rust", "Kotlin", "Swift",
        "Ruby", "PHP", "Scala", "Elixir", "JavaScript", "TypeScript",
    ),
    "machine learning": (
        "machine learning", "deep learning", "natural language processing",
        "computer vision", "recommender systems", "generative AI",
        "PyTorch", "TensorFlow", "scikit-learn", "XGBoost", "LightGBM",
    ),
    "cloud platforms": (
        "Amazon Web Services", "Microsoft Azure", "Google Cloud Platform",
        "Kubernetes", "Docker", "Terraform", "CloudFormation", "Pulumi",
    ),
    "web frameworks": (
        "React", "Vue.js", "Angular", "Svelte", "Next.js", "Nuxt", "Remix",
    ),
    "marketing channels": (
        "search engine optimization", "search engine marketing",
        "content marketing", "email marketing", "paid social",
        "social media management", "influencer marketing", "affiliate marketing",
    ),
    "accounting and finance": (
        "accounting", "financial reporting", "GAAP", "IFRS",
        "financial modeling", "budgeting", "financial analysis",
        "accounts payable", "accounts receivable", "general ledger",
    ),
    "people operations": (
        "talent acquisition", "recruitment", "candidate sourcing",
        "applicant tracking systems", "HRIS", "employee onboarding",
        "employee relations", "performance management", "people analytics",
    ),
    "sales lifecycle": (
        "sales prospecting", "lead qualification", "pipeline management",
        "account management", "sales forecasting", "customer success",
        "upselling", "cross-selling", "customer retention",
    ),
    "design practice": (
        "UX research", "user interviews", "usability testing",
        "information architecture", "interaction design", "UI design",
        "prototyping", "wireframing", "Figma", "Sketch",
    ),
    "operations excellence": (
        "process improvement", "Lean", "Six Sigma", "quality assurance",
        "quality management", "process mapping", "root cause analysis",
        "supply chain management", "inventory management", "logistics",
    ),
}


FAMILY_RELATIONSHIPS: dict[str, tuple[str, ...]] = {
    "software development": ("web and frontend", "DevOps and cloud", "data and machine learning"),
    "data and machine learning": ("software development", "operations", "finance and accounting"),
    "web and frontend": ("software development", "design", "marketing"),
    "DevOps and cloud": ("software development", "data and machine learning", "operations"),
    "marketing": ("sales", "design", "data and machine learning"),
    "finance and accounting": ("operations", "data and machine learning", "sales"),
    "human resources": ("operations", "sales", "marketing"),
    "sales": ("marketing", "human resources", "finance and accounting"),
    "design": ("web and frontend", "marketing", "software development"),
    "operations": ("finance and accounting", "DevOps and cloud", "human resources"),
}


def _key(value: str) -> str:
    """Normalize superficial punctuation so aliases resolve consistently."""
    return " ".join(value.casefold().replace(".", " ").split())


_CANONICAL: dict[str, str] = {
    _key(skill): skill
    for categories in SKILL_TAXONOMY.values()
    for skills in categories.values()
    for skill in skills
}
_ALIAS_LOOKUP: dict[str, str] = {_key(alias): target for alias, target in ALIASES.items()}


def normalize_skill(value: str) -> str:
    """Collapse common shorthand and case variants into taxonomy labels."""
    key = _key(value.strip())
    return _ALIAS_LOOKUP.get(key, _CANONICAL.get(key, value.strip()))


def skills_for_family(family: str) -> tuple[str, ...]:
    """Expose a stable family vocabulary for reproducible generation."""
    categories = SKILL_TAXONOMY[family]
    return tuple(skill for skills in categories.values() for skill in skills)


def all_skills() -> tuple[str, ...]:
    """Provide one sorted vocabulary for audits and generic feature extraction."""
    return tuple(sorted({skill for family in SKILL_TAXONOMY.values() for skills in family.values() for skill in skills}, key=str.casefold))


def taxonomy_categories() -> Mapping[str, Mapping[str, tuple[str, ...]]]:
    """Keep category membership available without duplicating taxonomy data."""
    return SKILL_TAXONOMY
