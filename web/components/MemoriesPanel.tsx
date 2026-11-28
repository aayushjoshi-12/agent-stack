"use client";

import { useEffect, useState } from "react";
import { api, type Conn, type Memory } from "@/lib/api";

/** The facts kept for you across conversations: edit or forget each. */
export function MemoriesPanel({
  conn,
  onClose,
  onError,
}: {
  conn: Conn;
  onClose: () => void;
  onError: (e: unknown) => void;
}) {
  const [items, setItems] = useState<Memory[] | null>(null);

  useEffect(() => {
    let current = true;
    api
      .memories(conn)
      .then((rows) => current && setItems(rows))
      .catch((e) => current && onError(e));
    return () => {
      current = false;
    };
  }, [conn, onError]);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape" && !(e.target instanceof HTMLInputElement)) onClose();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);

  const save = async (item: Memory, key: string, value: string) => {
    try {
      const saved = await api.editMemory(conn, item.key, { key, value });
      setItems((now) => [saved, ...(now ?? []).filter((m) => m.key !== item.key && m.key !== saved.key)]);
      return true;
    } catch (e) {
      onError(e);
      return false;
    }
  };
  const forget = async (item: Memory) => {
    try {
      await api.forgetMemory(conn, item.key);
      setItems((now) => (now ?? []).filter((m) => m.key !== item.key));
    } catch (e) {
      onError(e);
    }
  };

  return (
    <div
      className="fixed inset-0 z-40 flex items-start justify-center overflow-y-auto bg-ink/50 p-4 sm:p-10"
      role="dialog"
      aria-modal="true"
      aria-label="Memories"
    >
      <div className="box w-full max-w-2xl bg-surface p-4">
        <div className="mb-3 flex items-center gap-2">
          <h2 className="flex-1 text-lg font-bold">
            Memories <span className="code font-normal text-soft">kept across conversations</span>
          </h2>
          <button type="button" className="btn btn-ghost" onClick={onClose} aria-label="Close memories">
            Close
          </button>
        </div>
        {items === null && <p className="code text-soft">Loading…</p>}
        {items?.length === 0 && <p className="text-soft">Nothing remembered yet.</p>}
        {items && items.length > 0 && (
          <ul className="space-y-2">
            {items.map((item) => (
              <li key={item.key} className="box-flat bg-paper p-2">
                <Row item={item} onSave={save} onForget={forget} />
              </li>
            ))}
          </ul>
        )}
      </div>
    </div>
  );
}

function Row({
  item,
  onSave,
  onForget,
}: {
  item: Memory;
  onSave: (item: Memory, key: string, value: string) => Promise<boolean>;
  onForget: (item: Memory) => Promise<void>;
}) {
  const [editing, setEditing] = useState(false);
  const [busy, setBusy] = useState(false);
  const [key, setKey] = useState(item.key);
  const [value, setValue] = useState(item.value);
  const act = (work: Promise<void>) => {
    setBusy(true);
    void work.finally(() => setBusy(false));
  };

  if (editing) {
    return (
      <form
        className="flex flex-wrap items-center gap-2"
        onSubmit={(e) => {
          e.preventDefault();
          if (key.trim() && value.trim()) act(onSave(item, key.trim(), value.trim()).then((ok) => setEditing(!ok)));
        }}
      >
        <input
          value={key}
          onChange={(e) => setKey(e.target.value)}
          aria-label="Memory name"
          className="code w-40 border-2 border-line bg-surface p-2"
        />
        <input
          value={value}
          onChange={(e) => setValue(e.target.value)}
          aria-label="Memory"
          className="code min-w-0 flex-1 border-2 border-line bg-surface p-2"
        />
        <button type="submit" className="btn btn-yellow" disabled={busy || !key.trim() || !value.trim()}>
          Save
        </button>
        <button type="button" className="btn btn-ghost" onClick={() => setEditing(false)}>
          Cancel
        </button>
      </form>
    );
  }
  return (
    <div className="flex flex-wrap items-center gap-2">
      <p className="min-w-0 basis-full break-words sm:basis-0 sm:flex-1">
        <span className="code font-bold">{item.key}</span> {item.value}
      </p>
      <button
        type="button"
        className="btn"
        disabled={busy}
        onClick={() => {
          setKey(item.key);
          setValue(item.value);
          setEditing(true);
        }}
      >
        Edit
      </button>
      <button type="button" className="btn btn-ghost" disabled={busy} onClick={() => act(onForget(item))}>
        Forget
      </button>
    </div>
  );
}
