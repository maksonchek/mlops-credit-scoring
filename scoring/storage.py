import os
from uuid import uuid4

import psycopg
from psycopg.types.json import Jsonb


def connect():
    return psycopg.connect(os.environ["DATABASE_URL"], connect_timeout=5)


def feature_records(features):
    """Сохранить точные значения модели и представить пропуски как JSON null."""
    return features.astype(object).where(features.notna(), None).to_dict(orient="records")


def save_predictions(features, probabilities, threshold, version, batch_id=None):
    rows = []
    for values, probability in zip(features, probabilities, strict=True):
        row = (uuid4(), version, batch_id, Jsonb(values), float(probability), threshold, int(probability >= threshold))
        rows.append(row)
    with connect() as db, db.cursor() as cursor:
        columns = "prediction_id, model_version, batch_id, features, probability, threshold, risk_class"
        with cursor.copy(f"COPY predictions ({columns}) FROM STDIN") as stream:
            for row in rows:
                stream.write_row(row)
    return [row[0] for row in rows]


def record_outcome(prediction_id, defaulted):
    with connect() as db:
        return db.execute("""
            INSERT INTO outcomes (prediction_id, defaulted)
            SELECT prediction_id, %s FROM predictions WHERE prediction_id = %s
            ON CONFLICT DO NOTHING RETURNING prediction_id
        """, (defaulted, prediction_id)).fetchone()


def read_history(version, batch_id):
    with connect() as db:
        rows = db.execute("""
            SELECT features, probability, defaulted
            FROM predictions LEFT JOIN outcomes USING (prediction_id)
            WHERE model_version = %s AND batch_id IS NOT DISTINCT FROM %s::uuid
            ORDER BY created_at DESC LIMIT 10000
        """, (version, batch_id)).fetchall()
    return rows
