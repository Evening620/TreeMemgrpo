from treemem.config import cli
from treemem.datasets.splits import prepare

if __name__ == "__main__":
    prepare(cli()[0])
