# Deploy: web and Telegram, always on, reached over Tailscale

`agent-stack serve` runs the web app (API and built UI, one port) and the Telegram bot in one
process. `agent-stack service install` makes it start at login or boot. Conversations live in
`~/.agent-stack`, so chats started in the TUI on the same machine are there too.

## Which machine

| Host | Fits | Watch out for |
|---|---|---|
| Old Linux PC | Best: always on; Docker works, and so will a sandbox | keep it updated |
| Laptop (macOS or Linux) | Fine while awake | it sleeps: `caffeinate -s` on macOS, or accept gaps |
| Old phone (Termux) | Telegram only | build the web UI elsewhere; no Playwright screenshots; no sandbox |
| Windows | Works (logon task) | `run_command` uses `cmd.exe`; less tested than macOS and Linux |

## Steps

1. **Install.** `git clone` the repo, then `uv sync` (Termux: `pkg install python git uv` first;
   not yet tried on a phone). With Node 20+, build the UI with
   `cd web && npm ci && npm run build:static`. On a phone, build it on another machine and copy
   `web/out/` across, or point `AGENT_STACK_WEB_UI` at it.
2. **The folder it works in.** Web, Telegram and `serve` work in `~/.agent-stack/workspace`
   unless `AGENT_STACK_WORKSPACE` (or `make serve WORKSPACE=...`) names another folder, such as
   a parent of your projects (`~/work`). The agent reaches anything else by path, with approval.
   The TUI keeps working in the folder you start it in.
3. **Secrets** go in `~/.agent-stack/.env` (`chmod 600`), or in the checkout's `.env`:
   ```
   OPENROUTER_API_KEY=...
   AGENT_STACK_WEB_TOKEN=<a long random string>     # openssl rand -hex 24
   AGENT_STACK_WEB_HOST=<this machine's Tailscale IP>   # tailscale ip -4
   TELEGRAM_BOT_TOKEN=...                            # leave out for web only
   AGENT_STACK_TELEGRAM_USERS=<your Telegram user id>
   AGENT_STACK_TELEGRAM_PRINCIPAL=tui:local-user    # same chats as the TUI and web
   ```
4. **Try it in the foreground:** `make serve` from the checkout (add `WORKSPACE=~/work` to pick
   the folder), or `agent-stack serve` after `make install-tool`. It prints what is on and where.
   Open `http://<tailscale-ip>:8765` from your phone or laptop on the tailnet and enter the token.
5. **Make it a service:** `make service` from the checkout (same `WORKSPACE=`; it builds the UI
   first; `make service-uninstall` removes it). It writes the platform's
   file and prints the commands that turn it on:
   - Linux: `systemctl --user enable agent-stack`, `systemctl --user restart agent-stack`, and
     `loginctl enable-linger $USER`.
   - macOS: `launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/dev.agent-stack.serve.plist`.
   - Termux: `pkg install termux-services`, `sv-enable agent-stack`, `termux-wake-lock`.
   - Windows: `schtasks /Create /TN agent-stack /TR "<home>\agent-stack-serve.cmd" /SC ONLOGON`.

   `agent-stack service show` prints the file without writing it, and
   `agent-stack service uninstall` removes it.

## Tailscale

Install Tailscale on the server and on each device you use, and sign in to the same tailnet. Bind
the web app to the server's Tailscale IP (`AGENT_STACK_WEB_HOST`), not `0.0.0.0`: only tailnet
devices can reach it then. For HTTPS, keep the default `127.0.0.1` and run
`tailscale serve --bg 8765`, then open `https://<machine>.<tailnet>.ts.net`. Telegram needs no
inbound port: the bot polls.

## Updating and logs

`git pull && uv sync && (cd web && npm ci && npm run build:static)`, then run `make service` again and the restart command it prints
(`systemctl --user restart agent-stack`, `launchctl kickstart -k gui/$(id -u)/dev.agent-stack.serve`,
`sv restart agent-stack`). `agent-stack service install` prints where its logs go.

## Safety

The agent runs commands on this machine. Approvals stay on (auto mode asks when unsure), the web
token is required, and Telegram answers only `AGENT_STACK_TELEGRAM_USERS`. Until a sandbox lands, run
it under a user account that holds nothing you would not hand the agent.
