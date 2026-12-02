CREATE TABLE molecules (
 id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
 project_id uuid NOT NULL REFERENCES projects(id),
 canonical_smiles text NOT NULL,
 metadata jsonb NOT NULL DEFAULT '{}',
 created_at timestamptz NOT NULL DEFAULT now(),
 UNIQUE(project_id,canonical_smiles),
 UNIQUE(project_id,id)
);
CREATE INDEX molecules_project_order ON molecules(project_id,created_at DESC,id DESC);
CREATE TABLE predictions (
 id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
 project_id uuid NOT NULL REFERENCES projects(id),
 molecule_id uuid NOT NULL,
 model_version_id uuid NOT NULL REFERENCES model_versions(id),
 input_smiles text NOT NULL,
 value double precision NOT NULL,
 uncertainty jsonb,
 applicability jsonb,
 target text NOT NULL,
 schema_version text NOT NULL,
 solubility_mol_l double precision,
 warnings jsonb NOT NULL,
 idempotency_key text,
 request_hash text,
 created_at timestamptz NOT NULL DEFAULT now(),
 FOREIGN KEY(project_id,molecule_id) REFERENCES molecules(project_id,id),
 UNIQUE(project_id,idempotency_key),
 UNIQUE(project_id,id)
);
CREATE INDEX predictions_project_order ON predictions(project_id,created_at DESC,id DESC);
CREATE INDEX predictions_molecule_order ON predictions(molecule_id,created_at DESC);
