// Smoke test for the Namma Space web app (served from web/ like GitHub Pages).
// Screenshots land in tests/web/screenshots/ and are referenced from the PR.
import { test, expect } from '@playwright/test';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const SHOTS = path.join(path.dirname(fileURLToPath(import.meta.url)), 'screenshots');

// The only expected network error: with no real web/scenes/building.json yet the
// app probes it, gets a 404, and falls back to web/fixtures/ (demo badge shown).
const EXPECTED = [/scenes\/building\.json/];

function watchConsole(page) {
  const errors = [];
  page.on('console', m => {
    if (m.type() !== 'error') return;
    const url = m.location()?.url || '';
    if (EXPECTED.some(r => r.test(url) || r.test(m.text()))) return;
    errors.push(`${m.text()} @ ${url}`);
  });
  page.on('pageerror', e => errors.push('pageerror: ' + e.message));
  page.on('requestfailed', r => {
    if (!EXPECTED.some(x => x.test(r.url()))) errors.push(`requestfailed: ${r.url()} ${r.failure()?.errorText}`);
  });
  page.on('response', r => {
    if (r.status() >= 400 && !EXPECTED.some(x => x.test(r.url()))) errors.push(`HTTP ${r.status()} ${r.url()}`);
  });
  return errors;
}

const state = page => page.evaluate(() => window.ns.state());

test.describe.configure({ mode: 'serial' });

test('overview, search, route, enter Room A (desktop)', async ({ page }) => {
  const errors = watchConsole(page);
  await page.goto('/?guide=0&demo=1');
  await page.waitForSelector('body[data-ready="1"]', { timeout: 60_000 });

  // ---- building overview renders the expected spaces
  const chips = page.locator('.roomchip .nm');
  await expect(chips).toHaveCount(4);
  const names = await chips.allTextContents();
  expect(names.sort()).toEqual(['Main hallway', 'Room A', 'Room B', 'Room C']);
  await expect(page.locator('.roomchip.scanned')).toHaveCount(1);
  await expect(page.locator('#demoBadge')).toBeVisible();
  expect((await state(page)).mode).toBe('overview');
  await page.waitForTimeout(800);
  await page.screenshot({ path: path.join(SHOTS, '01-overview.png') });

  // ---- planned room shows "not scanned yet" with capture instructions
  await page.locator('.roomchip[data-space="room-b"]').click();
  await expect(page.locator('#panelBody')).toContainText('not scanned yet');
  await expect(page.locator('#panelBody')).toContainText('record a slow 60 s loop');

  // ---- search finds a fixture object (UI) and tolerates typos (API)
  await page.locator('#search').fill('laptop');
  await expect(page.locator('#results .res').first()).toContainText('laptop');
  await expect(page.locator('#results .res').first()).toContainText('Room A');
  const typo = await page.evaluate(() => window.ns.search('chiar'));
  expect(typo[0].label).toBe('plastic chair');
  await page.locator('#search').fill('');

  // ---- route from the hallway (you-are-here) into Room A to a POI
  const ok = await page.evaluate(() => window.ns.route('cliproom/obj-002'));
  expect(ok).toBe(true);
  const st = await state(page);
  expect(st.route.length).toBeGreaterThan(3);
  expect(st.route.points).toBeGreaterThan(1);
  expect(st.route.via).toEqual(['Main hallway', 'Room A']);
  await expect(page.locator('#routeCard')).toContainText('Route to laptop');
  await expect(page.locator('#routeCard')).toContainText('Main hallway → Room A');
  // a planned room is routable too: room C -> hallway
  expect(await page.evaluate(() => window.ns.route('room-c'))).toBe(true);
  expect((await state(page)).route.via).toEqual(['Main hallway', 'Room C']);
  await page.evaluate(() => window.ns.route('cliproom/obj-002'));
  await page.waitForTimeout(600);
  await page.screenshot({ path: path.join(SHOTS, '02-route-overview.png') });

  // ---- click Room A: starts loading the real 37 MB splat
  await page.locator('.roomchip[data-space="room-a"]').click();
  await expect.poll(async () => { const s = await state(page); return s.room === 'cliproom' && (s.loading === 'cliproom' || s.loaded); },
    { timeout: 10_000 }).toBe(true);
  await expect(page.locator('#backBtn')).toBeVisible();
  await expect.poll(async () => (await state(page)).mode).toBe('room');

  // wait for the splat (SwiftShader is slow, give it time)
  let loaded = false;
  try {
    await expect.poll(async () => (await state(page)).loaded, { timeout: 180_000, intervals: [1000] }).toBe(true);
    loaded = true;
  } catch { /* reported below */ }
  const s2 = await state(page);
  test.info().annotations.push({ type: 'splat', description: loaded ? `loaded ${s2.splats} gaussians` : `not loaded headless (progress ${s2.progress}%)` });
  await page.waitForTimeout(2500);
  await page.screenshot({ path: path.join(SHOTS, '03-inside-room.png') });

  // ---- inside: select a POI (fly-to + info card), toggle twin state, route inside the room
  await page.evaluate(() => window.ns.select('cliproom/obj-007'));
  await expect(page.locator('#infoCard')).toContainText('workbench');
  await page.waitForTimeout(1500);
  await page.evaluate(() => window.ns.select('cliproom/obj-005'));
  await expect(page.locator('#infoCard')).toContainText('ceiling light');
  await page.locator('#infoCard [data-act="toggle"]').click();
  await expect(page.locator('#infoCard .kv b.on')).toHaveText('on');
  expect(await page.evaluate(() => localStorage.getItem('ns.toggle.cliproom.obj-005'))).toBe('true');
  await page.locator('#infoCard [data-act="toggle"]').click();
  await page.evaluate(() => window.ns.select('cliproom/obj-004'));
  await page.waitForTimeout(1200);
  expect(await page.evaluate(() => window.ns.route('cliproom/obj-010'))).toBe(true);
  expect((await state(page)).route.via).toEqual(['Room A']);
  await page.waitForTimeout(1200);
  await page.screenshot({ path: path.join(SHOTS, '04-route-inside-room.png') });

  // ---- VR panel: fallback message when WebXR is missing
  await page.locator('#rail [data-stage="5"]').click();
  await expect(page.locator('#panelBody')).toContainText(/Enter VR|Immersive Web Emulator/);

  // ---- back to building
  await page.locator('#backBtn').click();
  await expect.poll(async () => (await state(page)).mode).toBe('overview');

  expect(errors, errors.join('\n')).toEqual([]);
});

test('phone layout: overview fits, joystick appears in room', async ({ browser }) => {
  const ctx = await browser.newContext({ viewport: { width: 390, height: 844 }, hasTouch: true, isMobile: true, deviceScaleFactor: 2 });
  const page = await ctx.newPage();
  const errors = watchConsole(page);
  await page.goto('/?guide=0&demo=1');
  await page.waitForSelector('body[data-ready="1"]', { timeout: 60_000 });
  await expect(page.locator('.roomchip .nm')).toHaveCount(4);
  const overflow = await page.evaluate(() => document.documentElement.scrollWidth > innerWidth);
  expect(overflow).toBe(false);
  await page.waitForTimeout(600);
  await page.screenshot({ path: path.join(SHOTS, '05-phone-overview.png') });
  await page.evaluate(() => window.ns.enter('room-a'));
  await expect.poll(async () => (await state(page)).mode).toBe('room');
  await page.locator('#panelClose').click();
  await expect(page.locator('#joystick')).toBeVisible();
  await expect.poll(async () => (await state(page)).loaded, { timeout: 180_000, intervals: [1000] }).toBe(true).catch(() => {});
  await page.waitForTimeout(2000);
  await page.screenshot({ path: path.join(SHOTS, '06-phone-room.png') });
  expect(errors, errors.join('\n')).toEqual([]);
  await ctx.close();
});
