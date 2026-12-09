"""Real native worker job against a disposable PostgreSQL database.

Set DATABASE_URL, NATIVE_INFERENCE_EXECUTABLE, NATIVE_INFERENCE_ARTIFACTS,
and NATIVE_TEST_PHOTO. Run this script only against an isolated test database.
"""
import hashlib
import os
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from PIL import Image
from pillow_heif import register_heif_opener

from backend import api, db, worker
from backend.native_inference_service import NativeInferenceService

register_heif_opener()
assert db.DATABASE_URL.endswith('/swimmable_inference_test'), 'requires disposable test database'
photo = Path(os.environ['NATIVE_TEST_PHOTO'])
with Image.open(photo) as image:
    width, height, format_name = image.width, image.height, image.format
photo_hash = hashlib.sha256(photo.read_bytes()).hexdigest()
db.migrate()
photo_id, job_id = uuid4(), uuid4()
with TemporaryDirectory() as directory:
    os.environ['PRIVATE_STORE'] = directory
    original = Path(directory) / ('original' + photo.suffix)
    shutil.copyfile(photo, original)
    with db.connection() as conn:
        for kind in ('air', 'sea'):
            conn.execute('INSERT INTO source_observations(source,station,measured_at,temperature_c) VALUES (%s,%s,now(),25)', (kind, 'native-test'))
        conn.execute("""INSERT INTO photos(id,sha256,private_path,original_name,captured_at,
                     offset_assumed,width,height,format) VALUES (%s,%s,%s,%s,now(),false,%s,%s,%s)""",
                     (photo_id, photo_hash, str(original), photo.name, width, height, format_name))
        conn.execute('INSERT INTO prediction_jobs(id,photo_id) VALUES (%s,%s)', (job_id, photo_id))
    service = NativeInferenceService(os.environ['NATIVE_INFERENCE_EXECUTABLE'], os.environ['NATIVE_INFERENCE_ARTIFACTS'])
    try:
        assert worker.process_one(service)
    finally:
        service.stop()
    with db.connection() as conn:
        row = conn.execute("""SELECT j.state,p.waviness,p.model_version,p.preprocessing_version,
                      p.preprocessing_seconds,p.prediction_seconds,r.score FROM prediction_jobs j
                      JOIN predictions p ON p.photo_id=j.photo_id
                      JOIN score_revisions r ON r.prediction_id=p.id WHERE j.id=%s""", (job_id,)).fetchone()
    assert row and row['state'] == 'completed', row
    assert row['model_version'] == worker.MODEL_VERSION and row['preprocessing_version'] == worker.PREPROCESSING_VERSION, row
    assert 0 <= row['waviness'] <= 1 and row['preprocessing_seconds'] >= 0 and row['prediction_seconds'] >= 0, row
    assert row['score'] is not None, row
    model_input = Path(directory) / 'model-inputs' / f'{photo_id}.jpg'
    assert model_input.is_file() and model_input.stat().st_size > 0, model_input
    expected = os.environ.get('NATIVE_TEST_GOLDEN_JPEG')
    if expected:
        assert model_input.read_bytes() == Path(expected).read_bytes(), 'model-input JPEG differs from CPU reference'
    diagnostic_dir = Path(directory) / 'diagnostics' / str(photo_id)
    assert {p.name for p in diagnostic_dir.iterdir()} == {
        'water-mask-448.png', 'selector-mask-224.png',
        'selected-source-region.jpg', 'final-model-input.jpg'
    }
    api.session = lambda request: None
    details = api.job(None, job_id)
    assert details['waviness'] == row['waviness'] and details['score'] == row['score'], details
    print({'state': row['state'], 'waviness': row['waviness'], 'score': row['score'],
           'model_version': row['model_version'], 'preprocessing_version': row['preprocessing_version']})
