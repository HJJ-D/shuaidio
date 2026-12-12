"""Archive visible dialogue and link listening evidence to its request."""

from alembic import op

revision = "20261211_scene_memory"
down_revision = None


def upgrade() -> None:
    op.execute("""
        CREATE TABLE chat_messages (
            id TEXT PRIMARY KEY,
            thread_id TEXT NOT NULL,
            role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
            content TEXT NOT NULL,
            reply_to TEXT REFERENCES chat_messages(id),
            created_at TIMESTAMPTZ NOT NULL DEFAULT clock_timestamp()
        );
        CREATE INDEX idx_chat_messages_thread_time ON chat_messages (thread_id, created_at);
        ALTER TABLE play_history ADD COLUMN context_id TEXT REFERENCES chat_messages(id);
        ALTER TABLE play_history ADD COLUMN play_instance_id TEXT UNIQUE;
        ALTER TABLE play_history ADD COLUMN end_reason TEXT
            CHECK (end_reason IN ('skip', 'ended', 'track_changed', 'closed'));
        CREATE INDEX idx_play_history_context ON play_history (context_id)
            WHERE context_id IS NOT NULL;
        ALTER TABLE user_events ADD COLUMN context_id TEXT REFERENCES chat_messages(id);
        ALTER TABLE user_events ADD COLUMN play_instance_id TEXT;
        CREATE INDEX idx_user_events_context ON user_events (context_id)
            WHERE context_id IS NOT NULL;
        CREATE INDEX idx_user_events_play_instance ON user_events (play_instance_id)
            WHERE play_instance_id IS NOT NULL;
    """)


def downgrade() -> None:
    op.execute("""
        ALTER TABLE user_events DROP COLUMN play_instance_id, DROP COLUMN context_id;
        ALTER TABLE play_history DROP COLUMN end_reason,
            DROP COLUMN play_instance_id, DROP COLUMN context_id;
        DROP TABLE chat_messages;
    """)
