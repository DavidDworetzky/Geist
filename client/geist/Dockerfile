# Use Node.js 24.22.1 as the base image
FROM node:24.22.1-alpine

# Set the working directory in the container and transfer ownership to the built-in non-root node user
WORKDIR /app
RUN chown node:node /app

# Copy package.json and package-lock.json
COPY --chown=node:node client/geist/package*.json ./

# Drop root privileges before installing and building so /app and /app/node_modules are owned by node (UID 1000)
USER node

# Install dependencies from the committed lockfile without lifecycle scripts
RUN npm ci --ignore-scripts --audit=false --fund=false

# Copy the rest of the client code
COPY --chown=node:node client/geist/ .

# Build the app
RUN npm run build

# The app binds to port 3000 by default
EXPOSE 3000

HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
  CMD ["wget", "--quiet", "--tries=1", "--spider", "http://127.0.0.1:3000/"]

# Run the app
CMD ["npm", "start"]
