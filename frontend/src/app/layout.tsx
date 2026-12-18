import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "AusPropVal AI — Australian Property Valuation & RBA Intelligence",
  description:
    "All-Australia supervised multimodal ML property valuation for any Australian street address: property specs, frontage, nearby schools & transit, RBA interest rates, suburb behaviour & house photo Vision AI.",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body className="min-h-screen antialiased selection:bg-emerald-100 selection:text-emerald-900">
        {children}
      </body>
    </html>
  );
}
