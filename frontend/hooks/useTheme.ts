"use client";

import { useCallback, useEffect, useState } from "react";

export type Theme = "light" | "dark";
const STORAGE_KEY = "telixia-theme";

/**
 * Light / dark theme. The first value is applied before paint by the inline script in
 * app/layout.tsx (no flash); this hook reads it back, then switches the `dark` class on <html>
 * and saves the choice. Every colour is a CSS variable, so the switch is instant, no reload.
 */
export function useTheme() {
  const [theme, setThemeState] = useState<Theme>("light");

  useEffect(() => {
    setThemeState(document.documentElement.classList.contains("dark") ? "dark" : "light");
  }, []);

  const setTheme = useCallback((next: Theme) => {
    const root = document.documentElement;
    root.classList.toggle("dark", next === "dark");
    root.style.colorScheme = next;
    try {
      localStorage.setItem(STORAGE_KEY, next);
    } catch {
      /* private mode: the theme still applies for this visit */
    }
    setThemeState(next);
  }, []);

  return { theme, setTheme };
}
