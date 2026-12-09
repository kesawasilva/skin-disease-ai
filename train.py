from training import train_model

if __name__ == "__main__":
    # More epochs = usually better results but longer training.
    train_model(epochs=6, max_per_class=1500)