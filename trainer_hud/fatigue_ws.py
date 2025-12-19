import asyncio, json, os, time
import websockets  # pip install websockets

WS_PORT = 8765
FATIGUE_FILE = os.path.join(os.path.dirname(__file__), "..", "fatigue.json")

clients = set()

async def handler(ws):
    clients.add(ws)
    print(f"[WS] client connected | clients={len(clients)}")
    try:
        await ws.wait_closed()
    finally:
        clients.discard(ws)
        print(f"[WS] client disconnected | clients={len(clients)}")

def get_fatigue_and_state():
    try:
        with open(FATIGUE_FILE, "r") as f:
            d = json.load(f)
        return float(d.get("fatigue", 0.0)), str(d.get("state", "OK"))
    except Exception as e:
        return 0.0, "OK"

async def broadcast_loop():
    last_log = 0.0
    while True:
        f, state = get_fatigue_and_state()
        msg = json.dumps({"fatigue": float(f), "state": state})

        dead = []
        for ws in clients:
            try:
                await ws.send(msg)
            except Exception:
                dead.append(ws)
        for ws in dead:
            clients.discard(ws)

        now = time.time()
        if now - last_log > 2.0:
            exists = os.path.exists(FATIGUE_FILE)
            print(f"[WS] running | file_exists={exists} | reading={FATIGUE_FILE} | last=({state},{f:.2f}) | clients={len(clients)}")
            last_log = now

        await asyncio.sleep(0.1)

async def main():
    print(f"[WS] Starting on ws://localhost:{WS_PORT}")
    print(f"[WS] Expecting fatigue file at: {FATIGUE_FILE}")
    await websockets.serve(handler, "0.0.0.0", WS_PORT)
    await broadcast_loop()

if __name__ == "__main__":
    asyncio.run(main())
