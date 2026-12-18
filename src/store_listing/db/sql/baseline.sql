-- Baseline schema for a fresh database. Alembic revision 0001 applies this.
-- Do not add CREATE DATABASE / \c here; the app connects to an existing DB.

-- Table: trend_queries
-- Stores the seed keywords and generated search queries, tagged with the
-- ingester `source` (google/tiktok/pinterest/amazon/etsy)
CREATE TABLE trend_queries (
    id SERIAL PRIMARY KEY,
    seed_keyword VARCHAR(255) NOT NULL,
    query VARCHAR(500) NOT NULL,
    source VARCHAR(20) NOT NULL DEFAULT 'google',
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
    UNIQUE(seed_keyword, query)
);

-- Table: trend_scores
-- Stores trend scores, deltas, and regional data for each query,
-- tagged with the ingester `source` (google/tiktok/pinterest/amazon)
CREATE TABLE trend_scores (
    id SERIAL PRIMARY KEY,
    query_id INTEGER NOT NULL REFERENCES trend_queries(id) ON DELETE CASCADE,
    score BIGINT NOT NULL,
    delta BIGINT DEFAULT 0,
    region VARCHAR(255) DEFAULT 'US',
    query_type VARCHAR(10) DEFAULT 'interest',
    source VARCHAR(20) NOT NULL DEFAULT 'google',
    trend_direction INTEGER,
    fetched_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX idx_trend_scores_query_id ON trend_scores(query_id);
CREATE INDEX idx_trend_scores_fetched_at ON trend_scores(fetched_at);
CREATE INDEX idx_trend_queries_seed ON trend_queries(seed_keyword);

-- Table: seed_candidates
CREATE TABLE seed_candidates (
    id SERIAL PRIMARY KEY,
    query VARCHAR(500) NOT NULL UNIQUE,
    source_seed VARCHAR(255) NOT NULL,
    source VARCHAR(20) NOT NULL DEFAULT 'google',
    query_type VARCHAR(10),
    score BIGINT,
    delta BIGINT,
    promotion_score BIGINT NOT NULL DEFAULT 0,
    status VARCHAR(20) DEFAULT 'pending',
    discovered_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
    promoted_at TIMESTAMP WITH TIME ZONE,
    archived_at TIMESTAMP WITH TIME ZONE
);

CREATE INDEX idx_seed_candidates_status ON seed_candidates(status);
CREATE INDEX idx_seed_candidates_source ON seed_candidates(source);
CREATE INDEX idx_seed_candidates_promotion_score ON seed_candidates(promotion_score);

-- Table: active_seeds
CREATE TABLE active_seeds (
    id SERIAL PRIMARY KEY,
    query VARCHAR(500) NOT NULL UNIQUE,
    promotion_score BIGINT NOT NULL DEFAULT 0,
    promoted_from_candidate_id INTEGER REFERENCES seed_candidates(id),
    origin VARCHAR(20) NOT NULL DEFAULT 'trend',
    theme VARCHAR(50),
    seasonal_window_end DATE,
    added_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
    archived_at TIMESTAMP WITH TIME ZONE
);

CREATE INDEX idx_active_seeds_origin ON active_seeds(origin);

INSERT INTO active_seeds (query, promotion_score, origin) VALUES
    ('funny t-shirt', 0, 'evergreen'),
    ('hoodie', 0, 'evergreen'),
    ('gift', 0, 'evergreen'),
    ('socks', 0, 'evergreen'),
    ('leggings', 0, 'evergreen'),
    ('custom mugs', 0, 'evergreen'),
    ('room decor', 0, 'evergreen'),
    ('wall art', 0, 'evergreen'),
    ('mom humor', 0, 'evergreen'),
    ('dad jokes', 0, 'evergreen'),
    ('gym fitness', 0, 'evergreen'),
    ('running', 0, 'evergreen'),
    ('quirky gifts', 0, 'evergreen'),
    ('novelty socks', 0, 'evergreen'),
    ('personalized gifts', 0, 'evergreen')
ON CONFLICT (query) DO NOTHING;

-- Table: source_health
CREATE TABLE source_health (
    source VARCHAR(20) PRIMARY KEY,
    consecutive_failures INTEGER NOT NULL DEFAULT 0,
    consecutive_empty INTEGER NOT NULL DEFAULT 0,
    last_error TEXT,
    last_error_at TIMESTAMP WITH TIME ZONE,
    last_success_at TIMESTAMP WITH TIME ZONE,
    issue_open BOOLEAN NOT NULL DEFAULT FALSE,
    last_issue_url TEXT,
    last_issue_number INTEGER,
    updated_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

DELETE FROM source_health WHERE source = 'marketplace';

-- Table: seed_curation_log
CREATE TABLE seed_curation_log (
    id SERIAL PRIMARY KEY,
    candidate_id INTEGER REFERENCES seed_candidates(id),
    action VARCHAR(20) NOT NULL,
    reasoning TEXT,
    event_context VARCHAR(100),
    llm_model VARCHAR(100),
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX idx_curation_log_action ON seed_curation_log(action);
CREATE INDEX idx_curation_log_event ON seed_curation_log(event_context);

-- Table: seed_product_tags
CREATE TABLE seed_product_tags (
    id SERIAL PRIMARY KEY,
    active_seed_id INTEGER NOT NULL REFERENCES active_seeds(id) ON DELETE CASCADE,
    tag VARCHAR(30) NOT NULL,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
    UNIQUE(active_seed_id, tag)
);

CREATE INDEX idx_seed_product_tags_tag ON seed_product_tags(tag);
CREATE INDEX idx_seed_product_tags_seed ON seed_product_tags(active_seed_id);

-- Table: design_briefs
CREATE TABLE design_briefs (
    id SERIAL PRIMARY KEY,
    concept TEXT NOT NULL,
    product_type VARCHAR(50) NOT NULL,
    specific_products TEXT[],
    audience TEXT,
    visual_style TEXT,
    confidence INTEGER NOT NULL DEFAULT 0,
    reasoning TEXT,
    llm_model VARCHAR(100),
    batch_id VARCHAR(50),
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
    image_key_raw TEXT,
    image_key_transparent TEXT,
    layout_type VARCHAR(30) DEFAULT 'full_bleed',
    headline_text TEXT,
    tagline_text TEXT,
    font_color VARCHAR(20),
    regeneration_feedback TEXT,
    scene_description TEXT,
    personal_use BOOLEAN NOT NULL DEFAULT FALSE,
    original_confidence INTEGER,
    last_reranked_at TIMESTAMP WITH TIME ZONE,
    voice VARCHAR(20) DEFAULT 'deadpan',
    font_family VARCHAR(40),
    style_preset VARCHAR(40),
    recommended_materials JSONB,
    text_plan JSONB,
    pricing JSONB,
    listing_description TEXT,
    image_status VARCHAR(30),
    image_error TEXT,
    copy_mode VARCHAR(20) DEFAULT 'caption',
    kicker_text TEXT,
    silhouette VARCHAR(40),
    subtitle_text TEXT,
    footer_text TEXT,
    label_plates JSONB,
    review_status VARCHAR(20),
    rejection_reason TEXT,
    rejected_at TIMESTAMP WITH TIME ZONE,
    rejection_feedback_reviewed_at TIMESTAMP WITH TIME ZONE
);

CREATE INDEX idx_design_briefs_product_type ON design_briefs(product_type);
CREATE INDEX idx_design_briefs_created_at ON design_briefs(created_at);
CREATE INDEX idx_design_briefs_batch_id ON design_briefs(batch_id);

-- Table: design_brief_sources
CREATE TABLE design_brief_sources (
    id SERIAL PRIMARY KEY,
    brief_id INTEGER NOT NULL REFERENCES design_briefs(id) ON DELETE CASCADE,
    active_seed_id INTEGER NOT NULL REFERENCES active_seeds(id) ON DELETE CASCADE,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
    UNIQUE(brief_id, active_seed_id)
);

CREATE INDEX idx_design_brief_sources_brief ON design_brief_sources(brief_id);
CREATE INDEX idx_design_brief_sources_seed ON design_brief_sources(active_seed_id);

-- Table: fabrication_materials
CREATE TABLE fabrication_materials (
    id SERIAL PRIMARY KEY,
    external_id VARCHAR(100) NOT NULL UNIQUE,
    name VARCHAR(255) NOT NULL,
    brand VARCHAR(100),
    substrate_type VARCHAR(50),
    color VARCHAR(100),
    sizes TEXT[],
    material_composition VARCHAR(255),
    product_type TEXT[],
    sku VARCHAR(100),
    unit_cost DECIMAL(10, 2),
    active BOOLEAN NOT NULL DEFAULT TRUE,
    attributes JSONB,
    updated_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX idx_fab_materials_product_type ON fabrication_materials(product_type);
CREATE INDEX idx_fab_materials_active ON fabrication_materials(active);
CREATE INDEX idx_fab_materials_external_id ON fabrication_materials(external_id);

-- Table: app_settings
CREATE TABLE app_settings (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL,
    updated_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
    updated_by TEXT
);
