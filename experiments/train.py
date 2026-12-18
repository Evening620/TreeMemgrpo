from treemem.config import cli
from treemem.training.trainer import train

if __name__ == "__main__":
    c, a = cli()
    train(c, a.resume)
