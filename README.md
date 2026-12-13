<p align="center">
  <img src="./assets/header.svg" alt="Alg0rhythm6 — algorithm × rhythm" width="100%">
</p>

<p align="center">
  <a href="https://github.com/Alg0rhythm6"><img src="https://img.shields.io/github/followers/Alg0rhythm6?style=flat-square&label=followers&labelColor=0b0f1a&color=a78bfa" alt="followers"></a>
  <img src="https://komarev.com/ghpvc/?username=Alg0rhythm6&style=flat-square&label=profile%20views&color=22d3ee" alt="profile views">
</p>

<p align="center"><i>Finding rhythm in code, writing algorithms in rhythm.</i></p>

<img src="./assets/divider.svg" width="100%">

### ⌁ About me

I love **reinforcement learning** and **robotics**, especially **robot arms**.<br>
My favorite part: training a policy in simulation, deploying it to real hardware, and watching it actually move.<br>
I also enjoy **Linux development**: living in the terminal and tinkering close to the system.

```python
class Alg0rhythm6:
    interests = ["Reinforcement Learning", "Robotics", "Robot Arms"]
    sim       = ["MuJoCo", "Isaac Lab"]
    deploy    = ["TensorRT", "ESP32", "STM32"]
    languages = ["Python", "C++", "Rust"]
    os        = "Linux"                     # home sweet terminal

    def life(self, env):
        obs = env.reset()
        while True:
            action = self.policy(obs)
            obs, reward, done, _ = env.step(action)
            self.learn(reward)          # a little better every step
```

### ⌁ Tech stack

<table>
  <tr>
    <td><b>Languages · OS</b></td>
    <td>
      <img src="https://img.shields.io/badge/Python-0b0f1a?style=for-the-badge&logo=python&logoColor=22d3ee" alt="Python">
      <img src="https://img.shields.io/badge/C++-0b0f1a?style=for-the-badge&logo=cplusplus&logoColor=22d3ee" alt="C++">
      <img src="https://img.shields.io/badge/Rust-0b0f1a?style=for-the-badge&logo=rust&logoColor=22d3ee" alt="Rust">
      <img src="https://img.shields.io/badge/Linux-0b0f1a?style=for-the-badge&logo=linux&logoColor=22d3ee" alt="Linux">
    </td>
  </tr>
  <tr>
    <td><b>Sim · Training</b></td>
    <td>
      <img src="https://img.shields.io/badge/MuJoCo-0b0f1a?style=for-the-badge&logo=deepmind&logoColor=a78bfa" alt="MuJoCo">
      <img src="https://img.shields.io/badge/Isaac_Lab-0b0f1a?style=for-the-badge&logo=nvidia&logoColor=a78bfa" alt="Isaac Lab">
    </td>
  </tr>
  <tr>
    <td><b>Deploy · Hardware</b></td>
    <td>
      <img src="https://img.shields.io/badge/TensorRT-0b0f1a?style=for-the-badge&logo=nvidia&logoColor=f472b6" alt="TensorRT">
      <img src="https://img.shields.io/badge/ESP32-0b0f1a?style=for-the-badge&logo=espressif&logoColor=f472b6" alt="ESP32">
      <img src="https://img.shields.io/badge/STM32-0b0f1a?style=for-the-badge&logo=stmicroelectronics&logoColor=f472b6" alt="STM32">
    </td>
  </tr>
</table>

### ⌁ Teaching a robot arm to clean up

<a href="https://alg0rhythm6.github.io/Alg0rhythm6/playground/#learn"><img src="./assets/learning.svg" width="100%" alt="A robot arm learning, generation by generation, to pick up trash and throw it into a bin"></a>

<sub>Trash lands at a random spot; the arm learns to pick it up and throw it into the bin. One neural network, trained end to end with PPO, steers the joints and opens and closes the gripper. The can is a real object: swing into it and it goes flying. The bin is out of reach, so it has to throw. Played at 8×, slowed to 3× at the moments that matter: kicking the can flying while exploring (gen 9), the first pick-up (gen 36), the first throw into the bin (gen 56) and training complete (gen 217). Then the weights freeze and the arm just runs what it learned.</sub>

<p align="center">
  <a href="https://alg0rhythm6.github.io/Alg0rhythm6/playground/"><img src="https://img.shields.io/badge/%E2%96%B6%20Play-steer%20the%20arm-22d3ee?style=for-the-badge&labelColor=0b0f1a" alt="Play: steer the arm yourself"></a>
  <a href="https://alg0rhythm6.github.io/Alg0rhythm6/playground/#learn"><img src="https://img.shields.io/badge/%E2%9C%A6%20Watch%20it%20learn-live%20in%20your%20browser-f472b6?style=for-the-badge&labelColor=0b0f1a" alt="Watch it learn live in your browser"></a>
</p>

### ⌁ Stats

<p align="center">
  <img height="165" src="https://github-readme-stats.vercel.app/api?username=Alg0rhythm6&show_icons=true&hide_border=true&bg_color=0b0f1a&title_color=a78bfa&icon_color=22d3ee&text_color=cbd5e1&ring_color=f472b6" alt="GitHub stats">
  <img height="165" src="https://github-readme-stats.vercel.app/api/top-langs/?username=Alg0rhythm6&layout=compact&hide=html,css,scss,javascript,typescript,jupyter%20notebook,qmake&langs_count=5&card_width=360&hide_border=true&bg_color=0b0f1a&title_color=a78bfa&text_color=cbd5e1" alt="Top languages">
</p>
<img src="./assets/divider.svg" width="100%">

<p align="center"><sub>observe → act → reward → repeat — every algorithm has a rhythm.</sub></p>
