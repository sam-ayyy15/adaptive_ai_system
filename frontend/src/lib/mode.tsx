import { createContext, useContext, useEffect, useState, type ReactNode } from "react";

/** Progressive disclosure: everyone starts in the simple view; technical detail is one switch away. */
const ModeCtx = createContext<{ technical: boolean; setTechnical: (v: boolean) => void }>({
  technical: false,
  setTechnical: () => {},
});

export function ModeProvider({ children }: { children: ReactNode }) {
  // ?technical=1 / ?technical=0 in the URL overrides the saved choice (handy for sharing a link in either view)
  const [technical, setTechnical] = useState(() => {
    const q = new URLSearchParams(window.location.search).get("technical");
    return q != null ? q === "1" : localStorage.getItem("irap.technical") === "1";
  });
  useEffect(() => localStorage.setItem("irap.technical", technical ? "1" : "0"), [technical]);
  return <ModeCtx.Provider value={{ technical, setTechnical }}>{children}</ModeCtx.Provider>;
}

export const useMode = () => useContext(ModeCtx);

/** Renders its children only when "Technical details" is switched on. */
export function Technical({ children }: { children: ReactNode }) {
  return useMode().technical ? <>{children}</> : null;
}
