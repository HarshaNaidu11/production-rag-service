from alembic import op

revision = "001_initial"
down_revision = None
branch_labels = None
depends_on = None


def upgrade():
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")
    op.execute("CREATE TABLE tenants (id uuid PRIMARY KEY, name varchar(100) NOT NULL, revision integer NOT NULL DEFAULT 0, created_at timestamptz NOT NULL DEFAULT now())")
    op.execute("""CREATE TABLE users (id uuid PRIMARY KEY, tenant_id uuid NOT NULL REFERENCES tenants(id) ON DELETE CASCADE,
        email varchar(254) NOT NULL UNIQUE, password_hash text NOT NULL, role varchar(10) NOT NULL CHECK (role IN ('admin','reader')), created_at timestamptz NOT NULL DEFAULT now())""")
    op.execute("""CREATE TABLE documents (id uuid PRIMARY KEY, tenant_id uuid NOT NULL REFERENCES tenants(id) ON DELETE CASCADE,
        title varchar(200) NOT NULL, content text NOT NULL, content_hash char(64) NOT NULL, chunk_version varchar(20) NOT NULL,
        embedding_model varchar(200) NOT NULL, created_at timestamptz NOT NULL DEFAULT now(), UNIQUE(tenant_id, content_hash), UNIQUE(tenant_id,id))""")
    op.execute("""CREATE TABLE chunks (id uuid PRIMARY KEY, tenant_id uuid NOT NULL, document_id uuid NOT NULL,
        ordinal integer NOT NULL, start_offset integer NOT NULL, end_offset integer NOT NULL, content text NOT NULL,
        embedding vector(768) NOT NULL, search_vector tsvector GENERATED ALWAYS AS (to_tsvector('english', content)) STORED,
        FOREIGN KEY (tenant_id, document_id) REFERENCES documents(tenant_id,id) ON DELETE CASCADE, UNIQUE(document_id,ordinal))""")
    op.execute("CREATE INDEX chunks_tenant ON chunks(tenant_id)")
    op.execute("CREATE INDEX chunks_lexical ON chunks USING gin(search_vector)")
    op.execute("CREATE INDEX chunks_semantic ON chunks USING hnsw(embedding vector_cosine_ops)")
    op.execute("""CREATE TABLE answer_cache (id uuid PRIMARY KEY, tenant_id uuid NOT NULL REFERENCES tenants(id) ON DELETE CASCADE,
        revision integer NOT NULL, pipeline varchar(300) NOT NULL, question text NOT NULL, normalized text NOT NULL,
        embedding vector(768) NOT NULL, response jsonb NOT NULL, created_at timestamptz NOT NULL DEFAULT now(),
        UNIQUE(tenant_id, revision, pipeline, normalized))""")
    op.execute("CREATE INDEX answer_cache_scope ON answer_cache(tenant_id,revision,pipeline)")
    op.execute("""CREATE TABLE query_runs (id uuid PRIMARY KEY, tenant_id uuid NOT NULL REFERENCES tenants(id) ON DELETE CASCADE,
        created_at timestamptz NOT NULL DEFAULT now(), pipeline varchar(300) NOT NULL, cache_status varchar(20) NOT NULL,
        latency_ms integer NOT NULL, input_tokens integer NOT NULL, output_tokens integer NOT NULL, embedding_tokens integer NOT NULL,
        cost_usd double precision NOT NULL, citations integer NOT NULL, abstained boolean NOT NULL)""")
    op.execute("CREATE INDEX query_runs_tenant_time ON query_runs(tenant_id, created_at DESC)")
    op.execute("""CREATE TABLE evaluations (id uuid PRIMARY KEY, tenant_id uuid NOT NULL REFERENCES tenants(id) ON DELETE CASCADE,
        report jsonb NOT NULL, created_at timestamptz NOT NULL DEFAULT now())""")


def downgrade():
    for table in ("evaluations", "query_runs", "answer_cache", "chunks", "documents", "users", "tenants"):
        op.execute(f"DROP TABLE {table}")
