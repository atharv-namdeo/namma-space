// Stage 1 helper: drop / pick any .ply/.ksplat/.splat and keep the last one in
// IndexedDB so it reopens instantly (kept from the earlier prototype).

const DB = 'nammaspace', STORE = 'scan';

function idb() {
  return new Promise((res, rej) => {
    const r = indexedDB.open(DB, 1);
    r.onupgradeneeded = () => r.result.createObjectStore(STORE);
    r.onsuccess = () => res(r.result);
    r.onerror = () => rej(r.error);
  });
}

export async function idbSet(key, val) {
  try {
    const db = await idb();
    return await new Promise((res, rej) => {
      const tx = db.transaction(STORE, 'readwrite');
      tx.objectStore(STORE).put(val, key);
      tx.oncomplete = () => res(true); tx.onerror = () => rej(tx.error);
    });
  } catch { return false; }
}

export async function idbGet(key) {
  try {
    const db = await idb();
    return await new Promise((res, rej) => {
      const tx = db.transaction(STORE, 'readonly');
      const rq = tx.objectStore(STORE).get(key);
      rq.onsuccess = () => res(rq.result); rq.onerror = () => rej(rq.error);
    });
  } catch { return undefined; }
}

export async function idbDel(key) {
  try {
    const db = await idb();
    return await new Promise(res => {
      const tx = db.transaction(STORE, 'readwrite');
      tx.objectStore(STORE).delete(key);
      tx.oncomplete = () => res(true); tx.onerror = () => res(false);
    });
  } catch { return false; }
}

export function readFile(file, onProgress) {
  return new Promise((res, rej) => {
    const fr = new FileReader();
    fr.onprogress = e => { if (e.lengthComputable) onProgress?.(e.loaded / e.total * 100); };
    fr.onload = () => res(fr.result);
    fr.onerror = () => rej(fr.error);
    fr.readAsArrayBuffer(file);
  });
}

export const ACCEPT = /\.(ply|ksplat|splat|mp4|mov|webm|mkv|avi|m4v)$/i;
export const ACCEPT_SPLAT = /\.(ply|ksplat|splat)$/i;
export const ACCEPT_VIDEO = /\.(mp4|mov|webm|mkv|avi|m4v)$/i;
