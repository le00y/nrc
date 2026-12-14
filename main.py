import torch


def main():
    if torch.cuda.is_available():
        print("torch cuda is available")


if __name__ == "__main__":
    main()
