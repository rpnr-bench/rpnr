# Notebook Environment Notes

These notes document the expected setup for running the submitted notebooks in
the EPFL RCP environment.

1. The project repository has already been cloned on EPFL RCP at
   `/scratch/rpnr`.
2. The GitHub MCP server release binary has already been downloaded in the
   project. If it does not work, rerun the installer script from the repository:

   ```bash
   cd /scratch/rpnr
   bash scripts/install-github-mcp.sh
   ```

3. The project `.env` file has already been configured with:
   - a third-party GitHub user token without admin permissions
   - an OpenCode API key

Do not commit the `.env` file or any credential values to the repository.
