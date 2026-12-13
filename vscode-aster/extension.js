const vscode = require("vscode");
const { execFile } = require("child_process");

function asterBin() {
  return vscode.workspace.getConfiguration("aster").get("binaryPath", "aster");
}

function activate(context) {
  const diag = vscode.languages.createDiagnosticCollection("aster");
  context.subscriptions.push(diag);
  context.subscriptions.push(
    vscode.commands.registerCommand("aster.check", async () => {
      const editor = vscode.window.activeTextEditor;
      if (!editor || editor.document.languageId !== "aster") return;
      const file = editor.document.uri.fsPath;
      const cfg = vscode.workspace.getConfiguration("aster");
      execFile(cfg.get("binaryPath", "aster"), ["check", file, "--json"], { timeout: 60000 }, (err, stdout) => {
        diag.clear();
        let sawError = false;
        for (const line of (stdout || "").split("\n")) {
          const lineTrim = line.trim();
          if (!lineTrim.startsWith("{")) continue;
          try {
            const d = JSON.parse(lineTrim);
            if (!d.code || d.line === undefined) continue;
            const sev = d.severity === "error" ? vscode.DiagnosticSeverity.Error : vscode.DiagnosticSeverity.Warning;
            const range = new vscode.Range(Math.max(0, d.line - 1), Math.max(0, d.col - 1), Math.max(0, d.line - 1), Math.max(0, d.col));
            diag.set(editor.document.uri, [new vscode.Diagnostic(range, `${d.code}: ${d.message}`, sev)]);
            sawError = sawError || d.severity === "error";
          } catch (e) { /* final {ok:true} line has no code */ }
        }
        vscode.window.showInformationMessage(sawError ? "ASTER check: errors found (see Problems)" : "ASTER check: OK");
      });
    }),
    vscode.commands.registerCommand("aster.plan", async () => {
      const editor = vscode.window.activeTextEditor;
      if (!editor) return;
      const cfg = vscode.workspace.getConfiguration("aster");
      execFile(cfg.get("binaryPath", "aster"), ["plan", editor.document.uri.fsPath, "--explain", "--format", "mermaid"], { timeout: 60000 }, async (err, stdout) => {
        await awaitOpen(stdout || String(err || ""));
      });
    }),
    vscode.commands.registerCommand("aster.runMock", async () => {
      const editor = vscode.window.activeTextEditor;
      if (!editor) return;
      const cfg = vscode.workspace.getConfiguration("aster");
      const bin = cfg.get("binaryPath", "aster");
      const panel = vscode.window.createOutputChannel("ASTER");
      panel.show(true);
      execFile(bin, ["run", editor.document.uri.fsPath, "--mock"], { timeout: 300000 }, (err, stdout, stderr) => {
        panel.appendLine(stdout || "");
        panel.appendLine(stderr || "");
        if (err) panel.appendLine(`exit: ${err.code}`);
      });
    })
  );
}

async function awaitOpen(text) {
  const doc = await vscode.workspace.openTextDocument({ content: text, language: "markdown" });
  await vscode.window.showTextDocument(doc, { preview: true });
}

function deactivate() {}

module.exports = { activate, deactivate };
