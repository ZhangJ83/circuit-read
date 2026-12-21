"""Use an installed CircuitRead package to read a local schematic."""
import argparse
from circuitread_universal.api import CircuitReadUniversalPipeline


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("image")
    args = parser.parse_args()
    reader = CircuitReadUniversalPipeline(checkpoint="1.0-Mix", batch_size=8)
    result = reader.process_file(args.image)
    print(result["markdown"])


if __name__ == "__main__":
    main()

