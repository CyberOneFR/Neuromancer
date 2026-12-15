import argparse
from . import train

def main() -> None:
    parser = argparse.ArgumentParser(prog="neuromancer")
    option = parser.add_subparsers(dest="command", required=True)

    training = option.add_parser("training", help="entraine le modèle")
    training.add_argument("--iters", type=int, default=train.MAX_ITERS, help="nombre de pas (défaut : MAX_ITERS)")

    generate = option.add_parser("generate", help="génère du texte avec le modèle entrainé")
    generate.add_argument("prompt", nargs="?", default="\n", help="le prompt")
    generate.add_argument("-n", "--tokens", type=int, default=500, help="nombre de caractères à générer")
    generate.add_argument("-t", "--temperature", type=float, default=0.8)
    generate.add_argument("-k", "--top-k", type=int, default=None)

    args = parser.parse_args()

    if args.command == "train":
        train.train(args.iters)
    else:
        train.generate(args.prompt, args.tokens, args.temperature, args.top_k)
