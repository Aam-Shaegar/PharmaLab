CREATE TABLE jobs (
 id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
 project_id uuid NOT NULL REFERENCES projects(id),
 model_version_id uuid NOT NULL REFERENCES model_versions(id),
 kind text NOT NULL CHECK(kind IN ('BATCH_PREDICTION','EXPLANATION')),
 source_prediction_id uuid,
 status text NOT NULL DEFAULT 'QUEUED' CHECK(status IN ('QUEUED','RUNNING','COMPLETED','FAILED','CANCELLED')),
 lease_until timestamptz,
 lease_epoch bigint NOT NULL DEFAULT 0,
 attempts integer NOT NULL DEFAULT 0 CHECK(attempts>=0),
 available_at timestamptz NOT NULL DEFAULT now(),
 total integer NOT NULL CHECK(total BETWEEN 1 AND 10000),
 idempotency_key text NOT NULL,
 request_hash text NOT NULL,
 created_at timestamptz NOT NULL DEFAULT now(),
 FOREIGN KEY(project_id,source_prediction_id) REFERENCES predictions(project_id,id),
 CHECK((kind='EXPLANATION')=(source_prediction_id IS NOT NULL)),
 CHECK((status='RUNNING')=(lease_until IS NOT NULL)),
 UNIQUE(project_id,kind,idempotency_key),
 UNIQUE(project_id,id)
);
CREATE INDEX jobs_owner_order ON jobs(project_id,created_at DESC,id DESC);
CREATE INDEX jobs_available ON jobs(status,available_at,created_at);
CREATE INDEX jobs_lease ON jobs(status,lease_until);
CREATE TABLE job_items (
 id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
 job_id uuid NOT NULL,
 project_id uuid NOT NULL,
 ordinal integer NOT NULL CHECK(ordinal>=0),
 input_id text NOT NULL,
 input_smiles text NOT NULL,
 status text NOT NULL DEFAULT 'PENDING' CHECK(status IN ('PENDING','SUCCEEDED','FAILED','CANCELLED')),
 prediction_id uuid UNIQUE,
 error_code text,
 UNIQUE(job_id,ordinal),
 UNIQUE(project_id,id),
 FOREIGN KEY(project_id,job_id) REFERENCES jobs(project_id,id),
 FOREIGN KEY(project_id,prediction_id) REFERENCES predictions(project_id,id)
);
CREATE INDEX job_items_pending ON job_items(job_id,status,ordinal);
ALTER TABLE predictions ADD COLUMN job_item_id uuid UNIQUE;
ALTER TABLE predictions ADD FOREIGN KEY(project_id,job_item_id) REFERENCES job_items(project_id,id);
CREATE TABLE explanations (
 id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
 prediction_id uuid NOT NULL REFERENCES predictions(id),
 job_id uuid NOT NULL UNIQUE REFERENCES jobs(id),
 method text NOT NULL,
 result jsonb NOT NULL,
 created_at timestamptz NOT NULL DEFAULT now()
);
