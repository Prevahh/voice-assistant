const { app, BrowserWindow } = require("electron");
const path = require("path");
const { spawn } = require("child_process");

let serverProcess = null;

function startServer() {
  const venvPython = path.join(__dirname, "..", ".venv", "bin", "python");
  const serverScript = path.join(__dirname, "..", "server.py");
  serverProcess = spawn(venvPython, [serverScript], {
    stdio: ["ignore", "pipe", "pipe"],
  });
  serverProcess.stdout.on("data", (d) => process.stdout.write(d));
  serverProcess.stderr.on("data", (d) => process.stderr.write(d));
  serverProcess.on("exit", (code) => {
    console.log(`Server exited with code ${code}`);
    serverProcess = null;
  });
}

function createWindow() {
  const win = new BrowserWindow({
    width: 480,
    height: 640,
    resizable: true,
    frame: true,
    transparent: false,
    backgroundColor: "#0a0a0a",
    webPreferences: {
      nodeIntegration: true,
      contextIsolation: false,
    },
  });

  win.loadFile(path.join(__dirname, "index.html"));
}

app.whenReady().then(() => {
  startServer();
  // Give server a moment to start
  setTimeout(createWindow, 1500);
});

app.on("window-all-closed", () => {
  if (serverProcess) {
    serverProcess.kill();
  }
  app.quit();
});
