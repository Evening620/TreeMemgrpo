from treemem.config import cli
from treemem.inference.evaluate import evaluate

if __name__ == "__main__":
    evaluate(*cli())
