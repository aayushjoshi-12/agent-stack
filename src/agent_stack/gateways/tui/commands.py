"""The prompt: what Enter does with the text, ``/`` commands and their completion list.

Plain text starts a run, or, while this tab's run is working, is queued into it. A built-in
``/command`` runs here; any other ``/name`` is a skill or an MCP prompt and goes to the model.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any

from textual.app import App
from textual.markup import escape
from textual.widgets import OptionList, Static
from textual.widgets.option_list import Option

from agent_stack.app.application import parse_export_args
from agent_stack.gateways.base import IMAGE_MARK_RE, Image, image_paths, load_images
from agent_stack.gateways.tui.chrome import PromptArea
from agent_stack.gateways.tui.rows import UserMessage
from agent_stack.gateways.tui.screens import MemoriesScreen

if TYPE_CHECKING:
    from agent_stack.app.application import Application
    from agent_stack.gateways.tui.tabs import Conversation

#: Typed on their own: ``exit`` closes this tab (the app, on the last one); ``quit`` leaves.
_CLOSE_WORDS = frozenset({"exit", "/exit"})
_QUIT_WORDS = frozenset({"quit"})

#: ``/name`` or ``/name args``, but not a path such as ``/etc/hosts``.
_COMMAND_RE = re.compile(r"^/[A-Za-z][\w-]*(\s|$)")


class CommandsMixin(App[None]):
    """Part of :class:`~agent_stack.gateways.tui.app.TuiApp`: prompt input and slash commands."""

    if TYPE_CHECKING:  # from the rest of TuiApp
        application: Application
        tab: Conversation
        _principal: str

        def _spawn(self, coro: Any) -> None: ...
        def _busy(self) -> bool: ...
        def _refresh_all(self) -> None: ...
        def _remove_welcome(self, tab: Conversation) -> None: ...
        def _bump_tokens(self, tab: Conversation, text: str) -> None: ...
        async def _start_run(
            self, tab: Conversation, text: str, images: tuple[Image, ...] = ()
        ) -> None: ...
        async def _open_reference(self, reference: str) -> None: ...
        async def action_new_session(self) -> None: ...
        async def action_close_tab(self) -> None: ...
        async def action_switch_session(self) -> None: ...
        async def action_rewind(self) -> None: ...
        async def action_show_branches(self) -> None: ...
        async def action_make_reference(self) -> None: ...
        async def _diff_branch(self, wanted: str) -> None: ...
        async def _merge_branch(self, wanted: str) -> None: ...
        async def action_restore_files(self) -> None: ...
        def action_help(self) -> None: ...

    def _builtins(self) -> dict[str, tuple[str, Any]]:
        return {
            "new": ("start a new conversation in a new tab", self.action_new_session),
            "close": ("close this tab; on the last tab, leave (also: exit)", self.action_close_tab),
            "sessions": ("open an earlier conversation", self.action_switch_session),
            "rewind": ("go back to an earlier message", self.action_rewind),
            "branches": ("draw this conversation's branches", self.action_show_branches),
            "diff": ("compare with another branch: /diff [branch] (default: the parent)", None),
            "merge": ("bring another branch's work in as a note: /merge <branch>", None),
            "ref": ("copy a reference to this point (or /ref <reference> to open one)", None),
            "files": ("put this conversation's files in the folder", self.action_restore_files),
            "mode": ("approval mode: /mode auto or /mode ask", None),
            "model": (
                "show or switch the model: /model provider:name, or auto mode's: "
                "/model decision:openrouter:name",
                None,
            ),
            "compact": ("summarise the conversation to free context: /compact [focus]", None),
            "mcp": ("MCP servers: state and tool counts", self.action_show_mcp),
            "memories": (
                "review suggested memories, edit or forget kept ones",
                self.action_memories,
            ),
            "gc": ("report what deleted chats left behind (deletes nothing)", self.action_gc),
            "export": ("save this conversation to a file: /export [md|json] [path]", None),
            "image": ("attach an image: /image <path> (or type @path in the prompt)", None),
            "help": ("keyboard shortcuts", self.action_help),
            "quit": ("leave (prints how to continue)", self.action_quit_app),
        }

    def command_entries(self) -> list[tuple[str, str, str]]:
        """Every ``/command`` as ``(name, description, kind)``: built-ins first, then skills and
        MCP prompts."""
        builtins = self._builtins()
        entries = [(name, desc, "builtin") for name, (desc, _) in builtins.items()]
        entries += [
            (c.name, c.description, c.kind)
            for c in self.application.slash_commands()
            if c.name not in builtins
        ]
        return entries

    def on_text_area_changed(self, event: Any) -> None:
        """Show the ``/`` completion list while a command name is being typed, and the images
        the prompt attaches under it."""
        popup = self.query_one("#completions", OptionList)
        text = event.text_area.text
        if event.text_area.id == "prompt":
            self._show_attachments(text)
        if (
            event.text_area.id != "prompt"
            or not text.startswith("/")
            or any(c.isspace() for c in text)
        ):
            popup.display = False
            return
        query = text[1:].lower()
        matches = [e for e in self.command_entries() if e[0].lower().startswith(query)]
        matches += [e for e in self.command_entries() if query in e[0].lower() and e not in matches]
        if not matches:
            popup.display = False
            return

        def row(name: str, desc: str, kind: str) -> str:
            # The tag sits beside the name and the description gets what is left of one line, so a
            # long name (mcp__server__prompt) never wraps the row.
            tag = "" if kind == "builtin" else f" ·{kind}"
            room = max(12, 76 - len(name) - len(tag))
            text = " ".join(desc.split())
            text = text if len(text) <= room else text[: room - 1].rstrip() + "…"
            return f"[bold $accent]/{name}[/][$foreground-muted]{tag}  {escape(text)}[/]"

        popup.clear_options()
        popup.add_options([Option(row(*entry), id=entry[0]) for entry in matches[:30]])
        popup.highlighted = 0
        popup.display = True

    def _show_attachments(self, text: str) -> None:
        """One chip per image the prompt attaches (``@path`` or a pasted path), before sending."""
        chips = self.query_one("#attachments", Static)
        prompt = self.query_one("#prompt", PromptArea)
        marked = [
            f"[b]Image #{n}[/b] {escape(prompt.pasted[n].name)}"
            for n in map(int, IMAGE_MARK_RE.findall(text))
            if n in prompt.pasted
        ]
        typed = [path.name for path in image_paths(text)[1]] if "." in text else []
        names = marked + [f"[b]image:[/b] {escape(name)}" for name in typed]
        chips.update("  ".join(names))
        chips.display = bool(names)

    async def action_quit_app(self) -> None:
        self.exit()

    async def _run_slash(self, text: str) -> bool:
        """Handle ``/name args`` if it is a built-in; True when it was (skills go to the model)."""
        head, _, argument = text.strip().partition(" ")
        name, argument = head[1:].lower(), argument.strip()
        if name == "ref":
            if argument.startswith("asref://"):
                await self._open_reference(argument)
            else:
                await self.action_make_reference()
            return True
        if name == "diff":
            await self._diff_branch(argument)
            return True
        if name == "merge":
            self._spawn(self._merge_branch(argument))  # the summary takes a model call
            return True
        if name == "mode":
            await self.action_toggle_approval_mode(argument or None)
            return True
        if name == "model":
            self._switch_model(argument)
            return True
        if name == "compact":
            self._spawn(self._compact(argument))  # waits for a running turn; keep the UI live
            return True
        if name == "export":
            await self._export(argument)
            return True
        if name == "image":  # puts "@path" in the prompt: the chip shows whether it is found
            if argument:
                quoted = f"'{argument}'" if " " in argument else argument
                self.query_one("#prompt", PromptArea).insert(f"@{quoted} ")
            else:
                self.notify("Usage: /image <path> (PNG, JPEG, WebP or GIF)")
            return True
        entry = self._builtins().get(name)
        if entry is None:
            return False
        outcome = entry[1]()
        if outcome is not None:  # most actions are coroutines; help is plain
            await outcome
        return True

    async def _compact(self, focus: str) -> None:
        """``/compact [focus]``: replace the conversation so far with a saved summary."""
        if self.tab.session_id is None:
            self.notify("Nothing to compact yet.")
            return
        self.notify("Compacting the conversation…")
        try:
            count = await self.application.compact_session(self.tab.session_id, focus)
        except Exception as exc:
            self.notify(f"Cannot compact: {exc}", severity="error")
            return
        self.notify(
            f"Compacted {count} messages into a summary; the next message starts from it."
            if count
            else "Nothing new to compact."
        )

    def action_show_mcp(self) -> None:
        """``/mcp``: list the MCP servers (starting them can take a while; the UI stays live)."""

        async def show() -> None:
            servers = await self.application.mcp_servers()
            lines = [s.line() for s in servers] or ["No MCP servers (add them to .mcp.json)."]
            self.notify("\n".join(lines), title="MCP servers", timeout=15)

        self._spawn(show())

    def action_gc(self) -> None:
        """``/gc``: a dry run of storage GC; deleting is ``agent-stack gc --apply``."""
        collector = self.application.storage_gc
        if collector is None:
            self.notify("Storage GC is not available here.")
            return

        async def show() -> None:
            report = await collector.collect()
            text = report.text().replace("--apply deletes", "agent-stack gc --apply deletes")
            self.notify(text, title="Storage GC", timeout=20)

        self._spawn(show())

    async def action_memories(self) -> None:
        """``/memories``: review suggested memories (P53), edit or forget the kept ones."""
        app = self.application
        rows = await app.memory_suggestions(self._principal)
        kept = await app.memories(self._principal)

        async def keep(sid: str, key: str | None, value: str | None) -> tuple[str, str]:
            row = await app.accept_memory_suggestion(self._principal, sid, key, value)
            return row.key, row.value

        async def reject(sid: str) -> None:
            await app.reject_memory_suggestion(self._principal, sid)

        async def edit(key: str, new_key: str, value: str) -> tuple[str, str]:
            item = await app.edit_memory(self._principal, key, value, new_key)
            return item.key, item.value

        async def forget(key: str) -> None:
            await app.forget_memory(self._principal, key)

        self.push_screen(
            MemoriesScreen(
                [(r.id, r.key, r.value) for r in rows],
                [(m.key, m.value) for m in kept],
                keep,
                reject,
                edit,
                forget,
            )
        )

    async def _export(self, argument: str) -> None:
        """``/export [md|json] [path]``: write the conversation into the workspace."""
        if self.tab.session_id is None:
            self.notify("Nothing to export yet.")
            return
        fmt, path = parse_export_args(argument)
        try:
            saved = await self.application.save_export(self.tab.session_id, fmt, path)
        except Exception as exc:
            self.notify(f"Cannot export: {exc}", severity="error")
            return
        self.notify(f"Exported to {saved}")

    def _switch_model(self, wanted: str) -> None:
        """``/model`` shows the models; ``/model provider:name`` switches the main one for the next
        runs, ``/model decision:openrouter:name`` auto mode's."""
        if not wanted:
            self.notify(
                f"Model: {self.application.get_model()}. "
                f"Auto mode: {self.application.get_auto_model() or 'rules only'}. "
                "Switch: /model provider:name or /model decision:openrouter:name"
            )
            return
        try:
            now = self.application.set_model(wanted)
        except Exception as exc:
            self.notify(f"Cannot switch model: {exc}", severity="error")
            return
        if now.startswith("decision:"):
            self.notify(f"Auto mode decides with {now}")
        else:
            self.notify(f"Model: {now} (from the next message on)")
        self._refresh_all()

    # ── approval mode ─────────────────────────────────────────────────────────
    async def action_toggle_approval_mode(self, wanted: str | None = None) -> None:
        """Flip who answers tool approvals first: you (ask) or the classifier (auto)."""
        current = self.application.get_approval_mode()
        target = wanted or ("auto" if current == "ask" else "ask")
        try:
            now = self.application.set_approval_mode(target)
        except Exception as exc:
            self.notify(f"Cannot switch mode: {exc}", severity="error")
            return
        text = (
            "Auto mode: a classifier decides what is safe; you are asked only when it is unsure."
            if now == "auto"
            else "Ask mode: you approve every gated action."
        )
        self.notify(text, severity="warning" if now == "auto" else "information", timeout=6)
        self._refresh_all()

    # ── input ─────────────────────────────────────────────────────────────────
    async def on_prompt_area_submitted(self, event: PromptArea.Submitted) -> None:
        text = event.text
        if text.strip() in _CLOSE_WORDS:
            self.query_one("#prompt", PromptArea).clear_text()
            await self.action_close_tab()
            return
        if text.strip() in _QUIT_WORDS:
            self.exit()
            return
        command = bool(_COMMAND_RE.match(text.strip()))
        rest, typed = image_paths(text)
        paths = [*event.images, *typed]  # pasted ones ([Image #N] stays in the text), then typed
        if self.tab.running and not command:
            try:
                queued_images = load_images(paths)
            except (OSError, ValueError) as exc:
                self.notify(str(exc), severity="error")
                return
            await self._queue_input(rest, queued_images)
            return
        prompt = self.query_one("#prompt", PromptArea)
        if command and text.strip()[1:].split()[0].lower() in self._builtins():
            self.query_one("#completions", OptionList).display = False
            prompt.clear_text()
            await self._run_slash(text)
            return
        if self._busy():
            return
        try:
            images = load_images(paths)
        except (OSError, ValueError) as exc:
            self.notify(str(exc), severity="error")
            return
        self.query_one("#completions", OptionList).display = False
        prompt.clear_text()
        if command:
            names = {c.name.lower().replace("_", "-") for c in self.application.slash_commands()}
            word = text.strip()[1:].split()[0].lower()
            # an MCP prompt is checked by the application (its servers may still be starting);
            # /agent is a delegation, handled when the prompt is sent
            if (
                word != "agent"
                and not word.startswith("mcp__")
                and word.replace("_", "-") not in names
            ):
                self.notify(
                    f"Unknown command {text.split()[0]}. Type / to see them.", severity="warning"
                )
                return
        if text.strip().startswith("asref://"):  # a pasted reference opens; it is not a prompt
            await self._open_reference(text.strip())
            return
        await self._submit_prompt(rest, images)

    async def _submit_prompt(self, text: str, images: tuple[Image, ...] = ()) -> None:
        tab = self.tab
        self._remove_welcome(tab)
        if tab.session_id is None:
            # A new tab is only a draft: the session is stored on first message, so opening
            # and quitting never leaves an empty conversation behind.
            tab.session_id = await self.application.new_session(self._principal)
        if tab.title is None:
            tab.title = IMAGE_MARK_RE.sub("", text).strip() or images[0].name
            await self._name_session(tab.session_id, tab.title)
        self._bump_tokens(tab, text)
        bubble = UserMessage(text, images=[image.name for image in images])
        tab.mount(bubble)
        delegated = _parse_delegation(text)
        if delegated is not None:
            # Honest delegation: the app can only start a run on the wired agent, so the
            # named subagent is reached by asking the model to delegate to it (P20).
            name, task = delegated
            text = f"Delegate this task to the `{name}` subagent: {task}"
        try:
            await self._start_run(tab, text, images)
        except ValueError as exc:  # an MCP prompt without the arguments it needs: nothing sent
            await bubble.remove()
            self.notify(str(exc), severity="error", timeout=10)

    async def _queue_input(self, text: str, images: tuple[Image, ...] = ()) -> None:
        """Send a message into the working run; the model reads it before its next step."""
        tab = self.tab
        if not await self.application.send_input(tab.run_id or "", text, images):
            self.notify("The run had just finished. Press enter to send it.", severity="warning")
            return
        self.query_one("#prompt", PromptArea).clear_text()
        bubble = UserMessage(text, queued=True, images=[image.name for image in images])
        tab.queued.append(bubble)
        tab.mount(bubble)

    async def action_edit_queued(self) -> None:
        """Take the latest queued message back into the prompt (edit it, or clear it to drop it)."""
        tab = self.tab
        if not tab.queued:
            return
        bubble = tab.queued[-1]
        if not await self.application.withdraw_input(tab.run_id or "", bubble.text):
            self.notify("The agent has already read that message.")
            return
        tab.queued.remove(bubble)
        await bubble.remove()
        prompt = self.query_one("#prompt", PromptArea)
        prompt.load_text(bubble.text)
        prompt.move_cursor(prompt.document.end)

    async def _name_session(self, session_id: str, text: str) -> None:
        """Persist the first message as the session's title so it is findable later."""
        try:
            await self.application.set_session_title(session_id, text[:80])
        except Exception:  # a cosmetic title must never block the message
            return


def _parse_delegation(text: str) -> tuple[str, str] | None:
    """Parse ``/agent <name> <task>`` or ``@<name> <task>`` into ``(name, task)``."""
    if text.startswith("/agent "):
        rest = text[len("/agent ") :].strip()
    elif text.startswith("@"):
        rest = text[1:].strip()
    else:
        return None
    parts = rest.split(maxsplit=1)
    if len(parts) < 2:
        return None
    return parts[0], parts[1]
