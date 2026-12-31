# Machine fault detection from sound

A neural network that listens to a recording of a machine and says which of three machines it is and whether it's running normally.

Team project for the Pattern Recognition and Neural Networks course at Cairo University, 2026.

## How it works

1. Each recording is cut or padded to 9 seconds and brought to the same volume.
2. It's turned into a picture of the sound: a mel spectrogram plus how it changes over time.
3. A residual CNN with 5 million parameters, trained from scratch in PyTorch, sorts it into one of six classes (three machines, normal or faulty).

## Results

Trained on 39,365 recordings and tested on 8,436 others from the same dataset, the model got one wrong. The split was random within one dataset, so this doesn't show how it would do on other machines or microphones.

![Training curves](training_curves.png)

## Run it

The trained model file is too large to include here. To create it, open `CNN_model.ipynb` on Kaggle with a GPU, set the dataset path and run all cells. It saves `best_cnn_model.pt` and `model_config.pkl`.

Put both next to `infer.py`, then:

```bash
pip install -r requirements.txt
python infer.py path/to/recordings
```

It expects files named `1.wav`, `2.wav` and so on, and writes the predicted classes to `results.txt` and the time per file to `time.txt`.

## Team

Adam El Masry, Julia Emad, Ahmed Wael and Mohamed Ahmed Sayed, with equal shares of the work.
