/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{js,ts,jsx,tsx}"],
  theme: {
    extend: {
      colors: {
        navy: {
          950: "#070d19",
          900: "#0b1324",
          850: "#101b33",
          800: "#162442",
        },
      },
    },
  },
  plugins: [],
};
