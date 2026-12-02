CREATE TABLE properties (
 id text PRIMARY KEY, name text NOT NULL, prediction_type text NOT NULL, target_unit text NOT NULL
);
INSERT INTO properties VALUES ('aqueous_solubility','Aqueous solubility','regression','log10(mol/L)');
CREATE TABLE model_versions (
 id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
 property_id text NOT NULL REFERENCES properties(id),
 model_key text NOT NULL,
 version text NOT NULL,
 manifest_hash text NOT NULL,
 status text NOT NULL CHECK (status IN ('ACTIVE','AVAILABLE','RETIRED')),
 metrics jsonb NOT NULL,
 details jsonb NOT NULL,
 UNIQUE(model_key,version)
);
CREATE UNIQUE INDEX one_active_model ON model_versions(property_id) WHERE status = 'ACTIVE';
