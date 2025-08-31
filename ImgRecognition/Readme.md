.\.venv\Scripts\activate
python src\data_gen\generate_shapes.py --config configs\data.yaml --train 10000 --val 1000 --test 1000


python -m src.train.train_classifier --config configs\train_classifier.yaml


.\.venv\Scripts\activate
python -m src.infer.predict --input data\raw\test\images --checkpoint checkpoints\best.pt --image-size 256

python -m src.infer.predict --input data\raw\smallTest --checkpoint checkpoints\best.pt --image-size 256


# Start
Start Api
.\.venv\Scripts\activate
uvicorn src.server.app:app --reload --port 8000

Start Web
cd web
npm install
npm run dev


Open http://localhost:5173