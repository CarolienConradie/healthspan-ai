// Component-test setup: DOM matchers plus an unmount between tests.
//
// Tests import { describe, it, expect } explicitly rather than relying on
// globals, matching the style of the existing unit tests, so cleanup has to be
// registered here rather than left to vitest's automatic teardown.
import { cleanup } from "@testing-library/react";
import "@testing-library/jest-dom/vitest";
import { afterEach } from "vitest";

afterEach(() => {
  cleanup();
});
