import * as React from "react";
import * as ReactDOM from "react-dom/client";
import App from "./App";
import { LanguageProvider } from "./context/language-context";
import "./index.css";

ReactDOM.createRoot(document.getElementById("root")!).render(
  <React.StrictMode>
    <LanguageProvider>
      <App />
    </LanguageProvider>
  </React.StrictMode>
);
