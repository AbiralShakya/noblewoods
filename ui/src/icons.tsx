import type { SVGProps } from "react";

type P = SVGProps<SVGSVGElement> & { size?: number };
const base = (size = 14): SVGProps<SVGSVGElement> => ({
  width: size, height: size, viewBox: "0 0 16 16", fill: "none", stroke: "currentColor",
  strokeWidth: 1.5, strokeLinecap: "round", strokeLinejoin: "round",
});

export const IconPaperclip = ({ size, ...p }: P) => (
  <svg {...base(size)} {...p}><path d="M10.5 4.5 5.4 9.6a1.5 1.5 0 0 0 2.1 2.1l5.3-5.3a3 3 0 0 0-4.2-4.2L3.2 7.6a4.5 4.5 0 0 0 6.4 6.4l4.1-4.1" /></svg>
);
export const IconPin = ({ size, ...p }: P) => (
  <svg {...base(size)} {...p}><path d="M6 2h4l-.5 4 2.5 2.5H4L6.5 6 6 2Z" /><path d="M8 8.5V14" /></svg>
);
export const IconLink = ({ size, ...p }: P) => (
  <svg {...base(size)} {...p}><path d="M6.5 9.5a3 3 0 0 0 4.2 0l2.1-2.1a3 3 0 0 0-4.2-4.2l-.7.7" /><path d="M9.5 6.5a3 3 0 0 0-4.2 0L3.2 8.6a3 3 0 0 0 4.2 4.2l.7-.7" /></svg>
);
export const IconTerminal = ({ size, ...p }: P) => (
  <svg {...base(size)} {...p}><rect x="1.5" y="2.5" width="13" height="11" rx="1.5" /><path d="m4.5 6 2 2-2 2M8.5 10.5h3" /></svg>
);
export const IconKey = ({ size, ...p }: P) => (
  <svg {...base(size)} {...p}><circle cx="5" cy="10.5" r="2.5" /><path d="m6.8 8.7 6.2-6.2M11 4.5l1.5 1.5M9.5 6l1 1" /></svg>
);
export const IconSun = ({ size, ...p }: P) => (
  <svg {...base(size)} {...p}><circle cx="8" cy="8" r="3" /><path d="M8 1v1.5M8 13.5V15M1 8h1.5M13.5 8H15M3 3l1 1M12 12l1 1M3 13l1-1M12 4l1-1" /></svg>
);
export const IconMoon = ({ size, ...p }: P) => (
  <svg {...base(size)} {...p}><path d="M13.5 9.5A5.5 5.5 0 1 1 6.5 2.5a4.5 4.5 0 0 0 7 7Z" /></svg>
);
export const IconX = ({ size, ...p }: P) => (
  <svg {...base(size)} {...p}><path d="m4 4 8 8M12 4l-8 8" /></svg>
);
export const IconSweep = ({ size, ...p }: P) => (
  <svg {...base(size)} {...p}><path d="M1.5 13c2-7 4-9 6.5-9s4 3 6.5 9" /><path d="M1.5 14.5h13" /></svg>
);
export const IconAssert = ({ size, ...p }: P) => (
  <svg {...base(size)} {...p}><path d="M8 1.5 14.5 13h-13L8 1.5Z" /><path d="M8 6v3.2M8 11.2v.1" /></svg>
);
export const IconArrow = ({ size, ...p }: P) => (
  <svg {...base(size)} {...p}><path d="M3 8h10M9 4l4 4-4 4" /></svg>
);
export const IconChevron = ({ size, ...p }: P) => (
  <svg {...base(size)} {...p}><path d="m6 4 4 4-4 4" /></svg>
);
export const IconFlame = ({ size, ...p }: P) => (
  <svg {...base(size)} {...p}><path d="M8 14.5a4.5 4.5 0 0 0 4.5-4.5C12.5 6.5 8 4 8 1.5 8 4 3.5 6.5 3.5 10A4.5 4.5 0 0 0 8 14.5Z" /></svg>
);
export const IconPlus = ({ size, ...p }: P) => (
  <svg {...base(size)} {...p}><path d="M8 3v10M3 8h10" /></svg>
);
export const IconMinus = ({ size, ...p }: P) => (
  <svg {...base(size)} {...p}><path d="M3 8h10" /></svg>
);
export const IconFit = ({ size, ...p }: P) => (
  <svg {...base(size)} {...p}><path d="M2 6V2h4M10 2h4v4M14 10v4h-4M6 14H2v-4" /></svg>
);
export const IconCopy = ({ size, ...p }: P) => (
  <svg {...base(size)} {...p}><rect x="5" y="5" width="9" height="9" rx="1.5" /><path d="M11 5V3.5A1.5 1.5 0 0 0 9.5 2h-6A1.5 1.5 0 0 0 2 3.5v6A1.5 1.5 0 0 0 3.5 11H5" /></svg>
);
export const IconSave = ({ size, ...p }: P) => (
  <svg {...base(size)} {...p}><path d="M3 2.5h8l2.5 2.5v8.5H2.5V3a.5.5 0 0 1 .5-.5Z" /><path d="M5 2.5v3.5h5V2.5M5 13.5V9.5h6v4" /></svg>
);
export const IconPanel = ({ size, ...p }: P) => (
  <svg {...base(size)} {...p}><rect x="1.5" y="2.5" width="13" height="11" rx="1.5" /><path d="M10 2.5v11" /></svg>
);
export const IconReturn = ({ size, ...p }: P) => (
  <svg {...base(size)} {...p}><path d="M13 3v5H4M7 5 4 8l3 3" /></svg>
);

export const Wordmark = () => (
  <svg width="22" height="22" viewBox="0 0 22 22" aria-hidden>
    <rect x="0.5" y="0.5" width="21" height="21" rx="4" fill="var(--surface-2)" stroke="var(--border-strong)" />
    <rect x="6.5" y="6.5" width="9" height="9" rx="1" fill="none" stroke="var(--accent)" strokeWidth="1.6" />
    <rect x="9.25" y="9.25" width="3.5" height="3.5" fill="var(--accent)" />
    <path d="M9 3.5v3M13 3.5v3M9 15.5v3M13 15.5v3M3.5 9h3M3.5 13h3M15.5 9h3M15.5 13h3" stroke="var(--text-3)" strokeWidth="1.2" strokeLinecap="round" />
  </svg>
);

export const IconDie = ({ size = 16, ...p }: P) => (
  <svg {...base(size)} {...p}><rect x="3" y="3" width="10" height="10" rx="2" /><rect x="6" y="6" width="4" height="4" rx="0.7" fill="currentColor" stroke="none" /></svg>
);
export const IconClose = IconX;
export const IconClip = IconPaperclip;
export const IconShare = IconLink;
