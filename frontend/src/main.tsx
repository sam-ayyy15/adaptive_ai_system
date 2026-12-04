import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { BrowserRouter, Route, Routes } from "react-router-dom";
import Layout from "./components/Layout";
import "./index.css";
import DatasetDetail from "./pages/DatasetDetail";
import Datasets from "./pages/Datasets";
import FluSurge from "./pages/FluSurge";
import Home from "./pages/Home";
import HowItWorks from "./pages/HowItWorks";
import { ModeProvider } from "./lib/mode";
import MetaLearning from "./pages/MetaLearning";
import Overview from "./pages/Overview";
import RunDetail from "./pages/RunDetail";
import Runs from "./pages/Runs";

const qc = new QueryClient({ defaultOptions: { queries: { refetchOnWindowFocus: false, retry: 1 } } });

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <QueryClientProvider client={qc}>
      <ModeProvider>
      <BrowserRouter>
        <Routes>
          <Route element={<Layout />}>
            <Route path="/" element={<Home />} />
            <Route path="/how" element={<HowItWorks />} />
            <Route path="/technical" element={<Overview />} />
            <Route path="/datasets" element={<Datasets />} />
            <Route path="/datasets/:id" element={<DatasetDetail />} />
            <Route path="/runs" element={<Runs />} />
            <Route path="/runs/:id" element={<RunDetail />} />
            <Route path="/meta" element={<MetaLearning />} />
            <Route path="/flu" element={<FluSurge />} />
          </Route>
        </Routes>
      </BrowserRouter>
      </ModeProvider>
    </QueryClientProvider>
  </StrictMode>,
);
