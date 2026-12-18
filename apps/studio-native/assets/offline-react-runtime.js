
(function(){
  const SVG_NS = "http://www.w3.org/2000/svg";
  const SVG_TAGS = new Set(["svg","path","circle","rect","line","polygon","polyline","ellipse","g","defs","linearGradient","radialGradient","stop","text","tspan","clipPath","mask","use"]);
  const Fragment = Symbol("Fragment");
  let rootComp = null;
  let rootContainer = null;
  let hooks = [];
  let hookIdx = 0;
  let pendingEffects = [];
  let effectCleanups = [];
  let renderQueued = false;

  function createElement(type, props, ...children) {
    const flat = [];
    const push = (c) => {
      if (c === null || c === undefined || typeof c === "boolean") return;
      if (Array.isArray(c)) { for (const x of c) push(x); }
      else flat.push(c);
    };
    push(children);
    return { type, props: { ...(props || {}), children: flat.length === 1 ? flat[0] : flat } };
  }

  function scheduleRender() {
    if (renderQueued) return;
    renderQueued = true;
    queueMicrotask(() => {
      renderQueued = false;
      performRender();
    });
  }

  function useState(init) {
    const idx = hookIdx++;
    if (!(idx in hooks)) {
      hooks[idx] = typeof init === "function" ? init() : init;
    }
    const setState = (next) => {
      const val = typeof next === "function" ? next(hooks[idx]) : next;
      if (!Object.is(hooks[idx], val)) {
        hooks[idx] = val;
        scheduleRender();
      }
    };
    return [hooks[idx], setState];
  }

  function useRef(init) {
    const idx = hookIdx++;
    if (!(idx in hooks)) hooks[idx] = { current: init };
    return hooks[idx];
  }

  function depsChanged(prev, next) {
    if (!prev || !next || prev.length !== next.length) return true;
    for (let i = 0; i < prev.length; i++) {
      if (!Object.is(prev[i], next[i])) return true;
    }
    return false;
  }

  function useMemo(factory, deps) {
    const idx = hookIdx++;
    const rec = hooks[idx];
    if (!rec || depsChanged(rec.deps, deps)) {
      const value = factory();
      hooks[idx] = { value, deps };
      return value;
    }
    return rec.value;
  }

  function useCallback(fn, deps) {
    return useMemo(() => fn, deps);
  }

  function useEffect(fn, deps) {
    const idx = hookIdx++;
    const rec = hooks[idx];
    if (!rec || deps === undefined || depsChanged(rec.deps, deps)) {
      hooks[idx] = { deps };
      pendingEffects.push({ idx, fn });
    }
  }

  function mountNode(vnode, isSvg) {
    if (vnode === null || vnode === undefined || typeof vnode === "boolean") {
      return document.createTextNode("");
    }
    if (typeof vnode === "string" || typeof vnode === "number") {
      return document.createTextNode(String(vnode));
    }
    if (Array.isArray(vnode)) {
      const frag = document.createDocumentFragment();
      for (const c of vnode) frag.appendChild(mountNode(c, isSvg));
      return frag;
    }
    if (vnode.type === Fragment) {
      const frag = document.createDocumentFragment();
      const ch = vnode.props?.children;
      if (Array.isArray(ch)) ch.forEach((c) => frag.appendChild(mountNode(c, isSvg)));
      else if (ch !== undefined) frag.appendChild(mountNode(ch, isSvg));
      return frag;
    }
    if (typeof vnode.type === "function") {
      return mountNode(vnode.type(vnode.props || {}), isSvg);
    }
    const tag = String(vnode.type);
    const nextSvg = isSvg || SVG_TAGS.has(tag);
    const el = nextSvg ? document.createElementNS(SVG_NS, tag) : document.createElement(tag);
    const props = vnode.props || {};
    for (const [k, v] of Object.entries(props)) {
      if (k === "children" || k === "key" || v === undefined || v === null) continue;
      if (k === "ref" && typeof v === "object") { v.current = el; continue; }
      if (k === "className") {
        el.setAttribute("class", String(v));
      } else if (k === "htmlFor") {
        el.setAttribute("for", String(v));
      } else if (k === "style" && typeof v === "object") {
        for (const [sk, sv] of Object.entries(v)) {
          if (sv !== undefined && sv !== null) el.style[sk] = typeof sv === "number" && !/^(opacity|zIndex|fontWeight|lineHeight|flex|flexGrow|flexShrink|order|gridColumn|gridRow)$/.test(sk) ? sv + "px" : String(sv);
        }
      } else if (k === "dangerouslySetInnerHTML" && v && v.__html !== undefined) {
        el.innerHTML = String(v.__html);
      } else if (k.startsWith("on") && typeof v === "function") {
        const evt = k.slice(2).toLowerCase();
        el.addEventListener(evt === "doubleclick" ? "dblclick" : evt, v);
      } else if (k === "value" && ("value" in el)) {
        el.value = String(v);
      } else if (k === "checked" && ("checked" in el)) {
        el.checked = Boolean(v);
      } else if (typeof v === "boolean") {
        if (v) el.setAttribute(k, "");
      } else {
        el.setAttribute(k, String(v));
      }
    }
    const ch = props.children;
    if (Array.isArray(ch)) ch.forEach((c) => el.appendChild(mountNode(c, nextSvg)));
    else if (ch !== undefined) el.appendChild(mountNode(ch, nextSvg));
    return el;
  }

  function performRender() {
    if (!rootComp || !rootContainer) return;
    hookIdx = 0;
    pendingEffects = [];
    // Preserve focus/selection across simple controlled input updates
    const active = document.activeElement;
    const activeTag = active && active.tagName;
    const activeIdx = active ? Array.from(rootContainer.querySelectorAll(activeTag || "*")).indexOf(active) : -1;
    const selStart = active && "selectionStart" in active ? active.selectionStart : null;

    const tree = typeof rootComp === "function" ? rootComp({}) : rootComp;
    rootContainer.innerHTML = "";
    rootContainer.appendChild(mountNode(tree, false));

    if (activeTag && activeIdx >= 0) {
      const nextEl = rootContainer.querySelectorAll(activeTag)[activeIdx];
      if (nextEl && typeof nextEl.focus === "function") {
        nextEl.focus();
        if (selStart !== null && "setSelectionRange" in nextEl) {
          try { nextEl.setSelectionRange(selStart, selStart); } catch {}
        }
      }
    }

    for (const eff of pendingEffects) {
      if (typeof effectCleanups[eff.idx] === "function") {
        try { effectCleanups[eff.idx](); } catch {}
      }
      const cleanup = eff.fn();
      effectCleanups[eff.idx] = typeof cleanup === "function" ? cleanup : null;
    }
  }

  window.React = { createElement, Fragment, useState, useEffect, useMemo, useCallback, useRef };
  window.useState = useState;
  window.useEffect = useEffect;
  window.useMemo = useMemo;
  window.useCallback = useCallback;
  window.useRef = useRef;
  window.Fragment = Fragment;
  window.ReactDOM = {
    createRoot(container) {
      rootContainer = container;
      return {
        render(el) {
          rootComp = el && typeof el.type === "function" ? () => el.type(el.props || {}) : el;
          performRender();
        },
      };
    },
  };
  window.__mountArtifact = function(comp) {
    rootContainer = document.getElementById("root");
    rootComp = comp;
    performRender();
  };
})();
