export interface ProjectEntry {
  title: string;
  description: string;
  tags: string[];
  status: string;
  href?: string;
  /** Optional public/ path or absolute HTTP(S) URL for a list thumbnail. */
  heroImage?: string;
  /** Leave empty for a decorative image already described by the title. */
  heroImageAlt?: string;
  figure?: string;
  /** Optional public/ path to a short MP4 shown in the card (muted, looping). */
  video?: string;
  /** Optional public/ path to an image shown before the video plays. */
  videoPoster?: string;
}
export const featuredProjects: ProjectEntry[] = [
   {
    title: "Robot Path Planning",
    description:
      "Robot path planing in uncertain environments using Single and Double Oracle algorithms," +
      "with an adversary chooses where to place sensors to increase the cost on the robot. " +
      "Implemented in Julia, with HiGHS as the LP solver.",
    tags: ["Robotics", "Path Planing", "Game Theory", "Optimisation", "Julia Programming Language"],
    status: "Project",
    href: "https://github.com/Nour-Aldein2/Adversary_Controlled_Planning",
    video: "/videos/robot-path-planning/iterations.mp4",
    videoPoster: "/videos/robot-path-planning/poster.png",
  },
  {
  title: "De Novo Molecular Identification from Mass Spectra",
  description:
    "Developed a generative model for de novo identification of small molecules " +
    "from their tandem mass spectra (MS/MS): a transformer encoder predicts a " +
    "chemical fingerprint from each spectrum, and a GPT decoder generates SMILES " +
    "strings for candidate structures from that fingerprint and the molecular formula.",
  tags: ["Generative AI", "Transformers", "Mass Spectrometry"],
  status: "Research Project",
  figure: "/interactive/spectrum-figure.html",
  },
  {
    title: "Automating Repetitive Line Drawing from a Reference and a Character Design",
    description:
      "A PPO agent trained in a custom simulated environment to imitate in-between artists and draw line art from a reference and a character design.",
    tags: ["Computer Graphics", "Deep RL", "PPO"],
    status: "Research Project",
  },
  {
    title: "Optimising MXene Stability with Deep Q-Learning",
    description:
      "A deep Q-learning agent trained in a custom environment to optimize MAX-to-MXene synthesis and enhance stability, leveraging a novel, custom-compiled dataset from the literature. The project will end with experimental validation of the agent's performance.",
    tags: ["Optimisation", "Deep RL", "Chemistry"],
    status: "Research Project",
  },
  {
    title: "Image Fusion for Cloud Removal from Satellite Images",
    description:
      "Benchmarking AI techniques from existing literature to compare their baseline results. The project also is focusing on testing and adapting novel image fusion techniques derived from other fields to evaluate their direct application in satellite image processing.",
    tags: ["Computer Vision", "AI", "Data Fusion"],
    status: "Project",
  },
  {
    title: "Quantum Machine Learning with Qiskit",
    description:
      "Hands-on quantum machine learning work using Qiskit, covering classifiers, optimization methods, and applied experimentation with quantum circuits.",
    tags: ["Qiskit", "Quantum ML", "Quantum Computing"],
    status: "Project",
  },
];
