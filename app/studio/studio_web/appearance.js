/* Runs before the stylesheet so the first painted frame uses the saved theme. */
(() => {
  'use strict';

  const key = 'shengjian:appearance-v1';
  const defaults = Object.freeze({ theme: 'midnight', texture: true, motion: true });
  const themes = new Set(['midnight', 'pearl', 'system']);
  const dark = window.matchMedia('(prefers-color-scheme: dark)');
  const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)');
  let canSave = true;
  let controls;

  function decode(raw) {
    let value;
    try { value = JSON.parse(raw); } catch { return defaults; }
    return {
      theme: themes.has(value?.theme) ? value.theme : defaults.theme,
      texture: typeof value?.texture === 'boolean' ? value.texture : defaults.texture,
      motion: typeof value?.motion === 'boolean' ? value.motion : defaults.motion,
    };
  }

  function read(fallback) {
    try { return decode(window.localStorage.getItem(key)); }
    catch { canSave = false; return fallback; }
  }

  let preferences = read(defaults);

  function render() {
    const appearance = preferences.theme === 'system'
      ? (dark.matches ? 'midnight' : 'pearl') : preferences.theme;
    const texture = preferences.texture;
    const motion = preferences.motion && !reducedMotion.matches;
    const root = document.documentElement;
    const nextTexture = texture ? 'on' : 'off';
    const nextMotion = motion ? 'on' : 'off';
    const changed = root.dataset.appearance !== appearance
      || root.dataset.texture !== nextTexture || root.dataset.motion !== nextMotion;
    root.dataset.appearance = appearance;
    root.dataset.texture = nextTexture;
    root.dataset.motion = nextMotion;
    root.style.colorScheme = appearance === 'midnight' ? 'dark' : 'light';

    if (controls) {
      for (const radio of controls.themes) radio.checked = radio.value === preferences.theme;
      controls.texture.checked = texture;
      controls.motion.checked = motion;
      controls.motion.disabled = reducedMotion.matches;
      controls.motionHint.textContent = reducedMotion.matches
        ? '系统已开启减少动态效果，工作室将保持静止。' : '生成和播放时，让光纹随状态流动。';
      controls.status.textContent = canSave ? '外观选择保存在此浏览器。' : '外观已在本页生效。浏览器暂时无法保存这项选择。';
    }
    if (changed) {
      window.dispatchEvent(new CustomEvent('studioappearancechange', { detail: { appearance, texture, motion } }));
    }
  }

  function change(field, value) {
    const latest = canSave ? read(preferences) : preferences;
    preferences = { ...latest, [field]: value };
    try {
      window.localStorage.setItem(key, JSON.stringify(preferences));
      canSave = true;
    } catch { canSave = false; }
    render();
  }

  function reset() {
    try { window.localStorage.removeItem(key); canSave = true; }
    catch { canSave = false; }
    preferences = defaults;
    render();
    return canSave;
  }

  function syncNavigation() {
    const links = [...document.querySelectorAll('.rail-nav a[href^="#"]')];
    // Private deep links can target a control inside one of the navigation sections.
    const target = document.getElementById(location.hash.slice(1));
    const matching = links.find(link => link.hash === location.hash)
      || links.find(link => target?.closest('section,details')?.id === link.hash.slice(1)) || links[0];
    for (const link of links) {
      if (link === matching) link.setAttribute('aria-current', 'location');
      else link.removeAttribute('aria-current');
    }
  }

  function bind() {
    const byId = id => document.getElementById(id);
    const dialog = byId('appearanceDialog');
    const trigger = byId('appearanceButton');
    controls = {
      themes: dialog.querySelectorAll('input[name="appearanceTheme"]'),
      texture: byId('appearanceTexture'), motion: byId('appearanceMotion'),
      motionHint: byId('appearanceMotionHint'), status: byId('appearanceStatus'),
    };
    for (const radio of controls.themes) {
      radio.addEventListener('change', () => {
        if (radio.checked && themes.has(radio.value)) change('theme', radio.value);
      });
    }
    controls.texture.addEventListener('change', () => change('texture', controls.texture.checked));
    controls.motion.addEventListener('change', () => change('motion', controls.motion.checked));
    trigger.addEventListener('click', () => {
      if (dialog.open) return;
      dialog.showModal();
      dialog.querySelector('input[name="appearanceTheme"]:checked')?.focus();
    });
    byId('appearanceClose').addEventListener('click', () => dialog.close());
    dialog.addEventListener('close', () => trigger.focus());
    syncNavigation();
    window.addEventListener('hashchange', syncNavigation);
    render();
  }

  window.StudioAppearance = Object.freeze({ reset });
  dark.addEventListener('change', render);
  reducedMotion.addEventListener('change', render);
  window.addEventListener('storage', event => {
    if (event.key !== key && event.key !== null) return;
    try { if (event.storageArea !== window.localStorage) return; } catch { return; }
    preferences = read(preferences);
    render();
  });
  window.addEventListener('pageshow', event => {
    if (event.persisted && canSave) { preferences = read(preferences); render(); }
  });
  render();
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', bind, { once: true });
  else bind();
})();
