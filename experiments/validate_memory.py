from treemem.analysis.audit import audit
from treemem.config import cli

if __name__ == "__main__":
    audit(cli()[0], tune=True)
