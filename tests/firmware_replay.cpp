// Replays a command script through the controller core and prints every reply, for comparison with the
// Python simulator (tests/test_app.py). Script lines: "@ <ms>" runs that long, ticking every control
// period; "! <joint index> <counts>" moves a servo; "~ <0|1>" toggles bus power; "# execution" as the
// first line fits the mode jumper; anything else is a command.
#include <memory>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "fake_bus.hpp"

int main() {
  static char line[1024], reply[1024];
  FakeBus bus;
  std::unique_ptr<glove1::Controller> c;
  uint32_t now = 0;
  while (fgets(line, sizeof line, stdin)) {
    line[strcspn(line, "\n")] = 0;
    if (!c) {
      if (!strncmp(line, "# start ", 8)) {
        now = (uint32_t)strtoul(line + 8, nullptr, 10);
        continue;
      }
      c = std::make_unique<glove1::Controller>(bus, !strcmp(line, "# execution"));
      printf("%s\n", c->begin(now) ? "BEGIN ok" : "BEGIN fault");
      if (line[0] == '#') continue;
    }
    if (!strcmp(line, "# begin")) {
      printf("%s\n", c->begin(now) ? "BEGIN ok" : "BEGIN fault");
    } else if (line[0] == '@') {
      for (long left = atol(line + 1); left > 0; left -= CONTROL_PERIOD_MS) {
        now += CONTROL_PERIOD_MS;
        bus.advance(CONTROL_PERIOD_MS);
        c->tick(now);
      }
    } else if (line[0] == '!') {
      int j = 0, counts = 0;
      if (sscanf(line + 1, "%d %d", &j, &counts) == 2 && j >= 0 && j < NUM_JOINTS) bus.servo[j].position = counts;
    } else if (line[0] == '~') {
      bus.power = atoi(line + 1) != 0;
    } else {
      c->handle(line, now, reply, sizeof reply);
      printf("%s\n", reply);
    }
  }
  return 0;
}
