CREATE TABLE predictions (
    prediction_id uuid PRIMARY KEY,
    created_at timestamptz NOT NULL DEFAULT now(),
    model_version text NOT NULL,
    batch_id uuid,
    features jsonb NOT NULL,
    probability double precision NOT NULL CHECK (probability BETWEEN 0 AND 1),
    threshold double precision NOT NULL,
    risk_class smallint NOT NULL CHECK (risk_class IN (0, 1))
);

CREATE INDEX model_history ON predictions (model_version, created_at DESC);

CREATE TABLE outcomes (
    prediction_id uuid PRIMARY KEY REFERENCES predictions,
    received_at timestamptz NOT NULL DEFAULT now(),
    defaulted smallint NOT NULL CHECK (defaulted IN (0, 1))
);
