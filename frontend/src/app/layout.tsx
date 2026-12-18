import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "AusPropVal AI — Australian Multimodal Property Valuation & RBA Simulator",
  description:
    "All-Australia supervised ML house price prediction combining property features, official RBA interest rates, suburb buyer/seller behaviour, and house-photo vision scoring.",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en" className="dark">
      <body className="min-h-screen antialiased selection:bg-emerald-500/30 selection:text-emerald-200">
        {children}
      </body>
    </html>
  );
}
