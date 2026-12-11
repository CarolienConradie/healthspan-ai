import { useEffect } from "react";
import { Link, NavLink, Navigate, Route, Routes, useLocation } from "react-router-dom";
import { Card } from "./components";
import Explorer from "./pages/Explorer";
import Fairness from "./pages/Fairness";
import Home from "./pages/Home";
import Methods from "./pages/Methods";
import Models from "./pages/Models";
import Research from "./pages/Research";

// Five destinations, ordered as a reader moves through the work: the answer
// first, then the evidence, then how it was produced. Nine items previously
// included two pairs that overlapped (Explorer/Data, Methodology/Ethics) and
// buried the findings in sixth place.
const LINKS = [
  { to: "/", label: "Home" },
  { to: "/research", label: "Findings" },
  { to: "/explorer", label: "Explore data" },
  { to: "/models", label: "Models" },
  { to: "/methods", label: "Methods" },
];

// One heading and one document title per route.
//
// Every page rendered its content straight into <main> with no <h1> — Card
// emits <h2> — so each route opened on a level-2 heading with no level 1 above
// it, and all seven shared the single <title> from index.html. For a screen
// reader that means nothing announces which page you landed on, and heading
// navigation starts mid-hierarchy.
//
// The heading is sr-only so the visual design is untouched: this is an
// accessibility gap, not a redesign.
const PAGE_TITLES: Record<string, string> = {
  "/": "Home",
  "/research": "Findings",
  "/explorer": "Explore the data",
  "/models": "Models",
  "/methods": "Methods",
  "/fairness": "Fairness",
};

function PageHeading() {
  const { pathname } = useLocation();
  // "/research/" renders the same page as "/research", so it gets the same title.
  const path = pathname.length > 1 ? pathname.replace(/\/+$/, "") : pathname;
  const name = PAGE_TITLES[path] ?? "Page not found";
  useEffect(() => {
    document.title = `${name} · HealthSpan AI`;
  }, [name]);
  return <h1 className="sr-only">{name}</h1>;
}

// Any other address: a mistyped or outdated link would otherwise open on an
// empty page under the nav, with nothing to say what went wrong.
function NotFound() {
  return (
    <Card title="Page not found">
      <p className="text-sm leading-relaxed text-ink-500">
        There is nothing at this address. The link may be mistyped or out of date.
      </p>
      <Link to="/" className="mt-3 inline-block text-sm font-medium text-brand-700 hover:text-brand-800">
        Go to the home page &rarr;
      </Link>
    </Card>
  );
}

function Logo() {
  return (
    <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-gradient-to-br from-brand-500 to-brand-700 shadow-sm">
      <svg width="20" height="20" viewBox="0 0 24 24" fill="none" aria-hidden>
        <path
          d="M12 21C8 17.5 4.5 14.5 4.5 10.75A4.75 4.75 0 0 1 12 7.3a4.75 4.75 0 0 1 7.5 3.45C19.5 14.5 16 17.5 12 21Z"
          stroke="white"
          strokeWidth="1.8"
          strokeLinejoin="round"
        />
        <path d="M9.4 11.4 11 13l3.6-3.6" stroke="white" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" />
      </svg>
    </div>
  );
}

export default function App() {
  return (
    <div className="flex min-h-screen flex-col">
      {/* The nav repeats on every page, so a keyboard user needs a way past
          it. */}
      <a
        href="#main"
        className="sr-only focus:not-sr-only focus:absolute focus:left-4 focus:top-4 focus:z-50 focus:rounded-lg focus:bg-brand-700 focus:px-4 focus:py-2 focus:text-sm focus:font-semibold focus:text-white"
      >
        Skip to content
      </a>
      <header className="sticky top-0 z-40 border-b border-ink-200/60 bg-white/80 backdrop-blur-md">
        <div className="mx-auto flex w-full max-w-6xl items-center justify-between px-4 py-3 sm:px-6">
          <div className="flex items-center gap-3">
            <Logo />
            <div>
              <p className="text-base font-bold leading-tight tracking-tight text-ink-900">
                HealthSpan <span className="text-brand-700">AI</span>
              </p>
              <p className="text-[11px] text-ink-600">
                NHANES 2005&ndash;2023 &middot; research &amp; education
              </p>
            </div>
          </div>
          <span className="pill hidden ring-1 ring-inset ring-brand-200 bg-brand-50 text-brand-700 sm:inline-flex">
            Explainable ML
          </span>
        </div>
        <nav className="mx-auto w-full max-w-6xl overflow-x-auto px-4 pb-2 sm:px-6 nice-scroll">
          <div className="flex gap-1">
            {LINKS.map((l) => (
              <NavLink
                key={l.to}
                to={l.to}
                end={l.to === "/"}
                className={({ isActive }) =>
                  `whitespace-nowrap rounded-lg px-3 py-1.5 text-sm font-medium transition ${
                    isActive
                      ? "bg-brand-700 text-white shadow-sm"
                      : "text-ink-500 hover:bg-ink-100 hover:text-ink-800"
                  }`
                }
              >
                {l.label}
              </NavLink>
            ))}
          </div>
        </nav>
      </header>

      <main id="main" className="mx-auto w-full max-w-6xl flex-1 px-4 py-8 sm:px-6">
        <PageHeading />
        <Routes>
          <Route path="/" element={<Home />} />
          <Route path="/research" element={<Research />} />
          <Route path="/explorer" element={<Explorer />} />
          <Route path="/models" element={<Models />} />
          <Route path="/methods" element={<Methods />} />

          {/* Fairness is subgroup model performance; it is reached from the
              Models page rather than the top nav, but the route is kept so
              existing links do not break. The old Methodology, Ethics and Data
              paths now redirect into the merged Methods page. */}
          <Route path="/fairness" element={<Fairness />} />
          <Route path="/methodology" element={<Navigate to="/methods" replace />} />
          <Route path="/ethics" element={<Navigate to="/methods" replace />} />
          <Route path="/data" element={<Navigate to="/methods" replace />} />
          {/* The What-if page was removed. Links to it, in old screenshots or
              bookmarks, land on the Models page instead of a 404. */}
          <Route path="/predict" element={<Navigate to="/models" replace />} />
          <Route path="*" element={<NotFound />} />
        </Routes>
      </main>

      <footer className="border-t border-ink-200/70 bg-white">
        <div className="mx-auto flex w-full max-w-6xl flex-col gap-2 px-4 py-6 text-xs text-ink-600 sm:flex-row sm:items-center sm:justify-between sm:px-6">
          <p>
            Research and education only &middot; not medical advice. Data:
            CDC/NCHS NHANES 2005&ndash;2023 (models trained on 2005&ndash;2020).
          </p>
          <p className="font-medium text-ink-500">
            Sleep &middot; Activity &middot; Wellbeing
          </p>
        </div>
      </footer>
    </div>
  );
}
