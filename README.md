# Number Guesser

A handwritten digit recognizer built from scratch with NumPy and a live drawing web app.

live demo - https://number-guesser-website.vercel.app/

![Demo](assets/webapp_screenshot.png)

## How to Use

### 1. Clone the repository

```bash
git clone https://github.com/Geet-Lahoty/Number-Guesser.git
cd Number-Guesser
```

### 2. Run the web app

Pre-trained weights (`website/weights.json`) are already included. Start a local HTTP server from the project root:

```bash
python -m http.server 8000 --directory website
```

Open `http://localhost:8000` in your browser:
- **Left click**: Draw
- **Right click**: Erase
- **`C`**: Clear canvas

### 3. Train the model yourself (optional)

1. Download the dataset from Kaggle: https://www.kaggle.com/datasets/oddrationale/mnist-in-csv
2. Create a `dataset/` folder in the project root and place the files inside as `dataset/train.csv` and `dataset/test.csv`.
3. Install dependencies and run `guesser.ipynb`:
   ```bash
   pip install numpy pandas matplotlib jupyter
   ```
   Running the notebook trains the network and updates `website/weights.json`.

NOTE : The frontend is heavily inspired from Sebastian Lague's video on neural networks. check it out - https://youtu.be/hfMk-kjRv4c 
