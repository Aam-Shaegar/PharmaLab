CREATE TABLE projects (
 id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
 owner_id uuid NOT NULL REFERENCES users(id),
 name text NOT NULL CHECK (length(trim(name)) BETWEEN 1 AND 160),
 description text NOT NULL DEFAULT '' CHECK (length(description) <= 4000),
 created_at timestamptz NOT NULL DEFAULT now(),
 archived_at timestamptz
);
CREATE INDEX projects_owner_order ON projects(owner_id,created_at DESC,id DESC);
