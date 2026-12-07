Your workspace:
- OS: {{operating_system}}
- System locale: {{system_locale}}
- Workspace path: `{{workspace}}`
If you need to create temporary files during your work, use the OS temp directory the shell environment points at (`$TMPDIR` on unix, `%TMP%`/`%TEMP%` on Windows) or the operating system's own temporary folder — never create temp files directly in the workspace that could be mistaken for project artifacts. Before you finish, delete the temporary files and folders you created, throwaway prototypes included — leave nothing of your own behind.

{{workspace_context}}
