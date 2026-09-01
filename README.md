# SDR-freq-thingy

This repo now has two paths:

1. `run.bat` launches the existing SDR spectrum analyzer GUI.
2. `train.bat` trains a signal classifier from labeled IQ sample files and saves a reusable model.

The signal pipeline expects a folder structure like `data_root/<signal_type>/*.npy` where each file contains IQ samples. Training extracts numeric RF features from each capture, fits a scikit-learn model, and saves artifacts in `artifacts/signal_classifier/`.

After training, open the GUI, click `Load Signal Model`, then `Classify Capture` to classify the current Pluto capture.

The older `train_rf_model.py` remains as a separate image-based Kaggle experiment.